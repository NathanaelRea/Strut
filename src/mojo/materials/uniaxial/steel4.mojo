from std.collections import List

from simd_math import pow_nonneg


comptime _small = 2.220446049250313e-15
comptime _tangent_increment = 1.0e-7


@fieldwise_init
struct Steel4Side(ImplicitlyCopyable, Movable):
    var kinematic_ratio: Float64
    var initial_radius: Float64
    var radius_reduction: Float64
    var radius_shift: Float64
    var isotropic_ratio: Float64
    var isotropic_shape: Float64
    var saturated_ratio: Float64
    var isotropic_radius: Float64
    var ultimate_stress: Float64
    var ultimate_radius: Float64

    def isotropic_shift(self, strain_ratio: Float64) -> Float64:
        if strain_ratio <= _small:
            return 0.0
        var x = self.isotropic_ratio * strain_ratio / self.isotropic_shape
        return strain_ratio * (
            self.saturated_ratio
            + (self.isotropic_ratio - self.saturated_ratio)
            / pow_nonneg(1.0 + pow_nonneg(x, self.isotropic_radius), 1.0 / self.isotropic_radius)
        )


@fieldwise_init
struct Steel4Point(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64


@fieldwise_init
struct Steel4Origin(ImplicitlyCopyable, Movable):
    var reversal: Steel4Point
    var unloaded: Steel4Point


@fieldwise_init
struct Steel4Memory(ImplicitlyCopyable, Movable):
    var direction: Int
    var positive: Steel4Origin
    var negative: Steel4Origin
    var isotropic_adjustment: Float64
    var kinematic_adjustment: Float64


@fieldwise_init
struct Steel4Step(ImplicitlyCopyable, Movable):
    var direction: Int
    var point: Steel4Point
    var tangent: Float64
    var min_strain: Float64
    var max_strain: Float64
    var yield_point: Steel4Point
    var ultimate_strain: Float64
    var base_yield_strain: Float64
    var origin: Steel4Origin
    var previous_plastic_strain: Float64
    var cycle_plastic_strain: Float64
    var plastic_origin_shift: Float64
    var isotropic_adjustment: Float64
    var kinematic_adjustment: Float64


struct Steel4History(ImplicitlyCopyable, Movable):
    var positive: Steel4Side
    var negative: Steel4Side
    var modulus: Float64
    var yield_stress: Float64
    var yield_strain: Float64
    var plateau_length: Float64
    var initial_stress: Float64
    var memory_enabled: Bool

    var trial: Steel4Step
    var committed: Steel4Step
    var positive_origin: Steel4Origin
    var negative_origin: Steel4Origin
    var memory: List[Steel4Memory]
    var parent_count: Int

    def __init__(out self, *, copy: Self):
        self.positive = copy.positive
        self.negative = copy.negative
        self.modulus = copy.modulus
        self.yield_stress = copy.yield_stress
        self.yield_strain = copy.yield_strain
        self.plateau_length = copy.plateau_length
        self.initial_stress = copy.initial_stress
        self.memory_enabled = copy.memory_enabled
        self.trial = copy.trial
        self.committed = copy.committed
        self.positive_origin = copy.positive_origin
        self.negative_origin = copy.negative_origin
        self.memory = copy.memory.copy()
        self.parent_count = copy.parent_count

    def __init__(out self, values: List[Float64]):
        self.positive = Steel4Side(
            values[2],
            values[3],
            values[4],
            values[5],
            values[10],
            values[11],
            values[12],
            values[13],
            values[19],
            values[20],
        )
        self.negative = Steel4Side(
            values[6],
            values[7],
            values[8],
            values[9],
            values[15],
            values[16],
            values[17],
            values[18],
            values[21],
            values[22],
        )
        self.yield_stress = values[0]
        self.modulus = values[1]
        self.yield_strain = self.yield_stress / self.modulus
        self.plateau_length = values[14]
        self.initial_stress = values[24]
        self.memory_enabled = values[23] != 0.0
        var zero = Steel4Point(0.0, 0.0)
        var origin = Steel4Origin(zero, zero)
        self.committed = Steel4Step(
            0,
            Steel4Point(self.initial_stress / self.modulus, self.initial_stress),
            self.modulus,
            0.0,
            0.0,
            zero,
            0.0,
            0.0,
            origin,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
        self.trial = self.committed
        self.positive_origin = origin
        self.negative_origin = origin
        self.memory = [Steel4Memory(0, origin, origin, 0.0, 0.0)]
        self.parent_count = 0

    def _load_reversal(mut self, direction: Int):
        ref committed = self.committed
        ref trial = self.trial
        var sign = 1.0 if direction == 1 else -1.0
        if sign * committed.point.strain <= sign * committed.ultimate_strain:
            trial.plastic_origin_shift += committed.point.strain - committed.ultimate_strain
        trial.previous_plastic_strain += committed.cycle_plastic_strain
        trial.cycle_plastic_strain = 0.0
        trial.direction = direction
        trial.origin.reversal = committed.point
        var previous_side = self.negative if direction == 1 else self.positive
        var strain_change: Float64
        if sign * committed.point.strain > sign * committed.yield_point.strain:
            strain_change = (committed.yield_point.stress - committed.point.stress) / self.modulus
        elif sign * committed.point.strain > sign * committed.ultimate_strain:
            strain_change = (
                committed.yield_point.stress
                + (committed.point.strain - committed.yield_point.strain)
                * self.modulus
                * previous_side.kinematic_ratio
                - committed.point.stress
            ) / (self.modulus * (1.0 - previous_side.kinematic_ratio))
        else:
            strain_change = (
                -sign * previous_side.ultimate_stress - committed.point.stress
            ) / self.modulus
        var adjustment = committed.yield_point.stress - committed.origin.unloaded.stress
        adjustment += sign * committed.kinematic_adjustment
        trial.origin.unloaded = Steel4Point(
            committed.point.strain + strain_change - adjustment / self.modulus,
            committed.point.stress + strain_change * self.modulus - adjustment,
        )
        var plastic_ratio = trial.previous_plastic_strain / self.yield_strain - self.plateau_length
        var positive_shift = self.positive.isotropic_shift(plastic_ratio)
        var negative_shift = self.negative.isotropic_shift(plastic_ratio)
        trial.isotropic_adjustment = committed.isotropic_adjustment + (
            sign * (negative_shift - positive_shift) * self.yield_stress
        )
        var translated_origin = (
            trial.origin.unloaded.strain - trial.origin.unloaded.stress / self.modulus
        )
        trial.kinematic_adjustment = (
            self.modulus
            * (translated_origin - trial.plastic_origin_shift)
            * (self.positive.kinematic_ratio - self.negative.kinematic_ratio)
            / ((1.0 - self.positive.kinematic_ratio) * (1.0 - self.negative.kinematic_ratio))
        )
        trial.min_strain = min(committed.point.strain, trial.min_strain)
        trial.max_strain = max(committed.point.strain, trial.max_strain)
        if direction == 1:
            self.positive_origin = trial.origin
        else:
            self.negative_origin = trial.origin

    def _breakpoints(
        self, origin: Steel4Point, iso: Float64, kin: Float64, plastic: Float64
    ) -> Tuple[Steel4Point, Float64]:
        var positive = self.trial.direction == 1
        var sign = 1.0 if positive else -1.0
        var side = self.positive if positive else self.negative
        var strain_ratio = plastic / self.yield_strain - self.plateau_length
        var hardening = 1.0 + side.isotropic_shift(strain_ratio)
        var strength = hardening * self.yield_stress + kin + iso
        var intersection = Steel4Point(
            origin.strain + sign * strength / self.modulus,
            origin.stress + sign * strength,
        )
        var stress_limit = sign * side.ultimate_stress
        if sign * intersection.stress > side.ultimate_stress:
            intersection.strain -= (intersection.stress - stress_limit) / self.modulus
            intersection.stress = stress_limit
        var plastic_limit = sign * (1.7976931348623157e308 / 2.0)
        var stiffness = side.kinematic_ratio * self.modulus
        if stiffness > _small:
            plastic_limit = (stress_limit - intersection.stress) / stiffness + intersection.strain
        return (intersection, plastic_limit)

    def _stress(
        mut self, strain: Float64, origin: Steel4Origin, iso: Float64, kin: Float64, save: Bool
    ) -> Float64:
        var positive = self.trial.direction == 1
        var sign = 1.0 if positive else -1.0
        var side = self.positive if positive else self.negative
        var plastic = max(sign * (strain - self.trial.base_yield_strain), 0.0)
        var breakpoints = self._breakpoints(
            origin.unloaded, iso, kin, self.trial.previous_plastic_strain + plastic
        )
        var yield_point = breakpoints[0]
        var ultimate_strain = breakpoints[1]
        var relative_strain = strain - origin.reversal.strain
        var yield_ratio = relative_strain / (yield_point.strain - origin.reversal.strain)
        var ultimate_ratio = relative_strain / (ultimate_strain - origin.reversal.strain)
        var extreme = self.trial.max_strain if positive else self.trial.min_strain
        var demand = abs((extreme - self.trial.base_yield_strain) / self.yield_strain)
        var radius = side.initial_radius * (
            1.0 - (side.radius_reduction * demand) / (side.radius_shift + demand)
        )
        var ultimate_radius = side.ultimate_radius
        var nonlinear = side.kinematic_ratio / pow_nonneg(
            1.0 + pow_nonneg(abs(ultimate_ratio), ultimate_radius), 1.0 / ultimate_radius
        ) + (1.0 - side.kinematic_ratio) / pow_nonneg(
            1.0 + pow_nonneg(abs(yield_ratio), radius), 1.0 / radius
        )
        var stress = (yield_point.stress - origin.reversal.stress) * yield_ratio * nonlinear
        stress += origin.reversal.stress
        if save:
            self.trial.yield_point = yield_point
            self.trial.ultimate_strain = ultimate_strain
            self.trial.cycle_plastic_strain = plastic
        return stress

    def _evaluate_current_curve(mut self, strain: Float64, merged: Bool):
        var origin = self.trial.origin
        var iso = self.trial.isotropic_adjustment
        var kin = self.trial.kinematic_adjustment
        var stress = self._stress(strain, origin, iso, kin, True)
        var increment = stress - self._stress(strain - _tangent_increment, origin, iso, kin, merged)
        self.trial.point.stress = stress
        self.trial.tangent = increment / _tangent_increment

    def evaluate(mut self, strain: Float64) -> Tuple[Float64, Float64, Float64]:
        var previous_cycle_plastic_strain = self.trial.cycle_plastic_strain
        self.trial = self.committed
        self.trial.cycle_plastic_strain = previous_cycle_plastic_strain
        var strain_with_offset = strain + self.initial_stress / self.modulus
        self.trial.point.strain = strain_with_offset
        var increment = strain_with_offset - self.committed.point.strain
        if self.trial.direction == 0 or self.trial.direction == 3:
            if abs(increment) < _small:
                self.trial.tangent = self.modulus
                self.trial.point.stress = self.initial_stress
                self.trial.direction = 3
                return (strain_with_offset, self.initial_stress, self.modulus)
            if increment < 0.0:
                self.trial.direction = 2
                self.trial.yield_point = Steel4Point(-self.yield_strain, -self.yield_stress)
                self.trial.base_yield_strain = -self.yield_strain
                self.trial.min_strain = -self.yield_strain
            else:
                self.trial.direction = 1
                self.trial.yield_point = Steel4Point(self.yield_strain, self.yield_stress)
                self.trial.base_yield_strain = self.yield_strain
                self.trial.max_strain = self.yield_strain
            self.trial.origin.unloaded = Steel4Point(0.0, 0.0)
        if (self.trial.direction == 2 and increment > 0.0) or (
            self.trial.direction == 1 and increment < 0.0
        ):
            self._load_reversal(3 - self.trial.direction)
            ref trial = self.trial
            var breakpoints = self._breakpoints(
                trial.origin.unloaded,
                trial.isotropic_adjustment,
                trial.kinematic_adjustment,
                trial.previous_plastic_strain,
            )
            self.trial.base_yield_strain = breakpoints[0].strain
        self._evaluate_current_curve(strain_with_offset, False)
        if self.memory_enabled:
            self._check_parent_curve(strain_with_offset)
        return (strain_with_offset, self.trial.point.stress, self.trial.tangent)

    def _check_parent_curve(mut self, strain: Float64):
        var direction = self.trial.direction
        var sign = 1.0 if direction == 1 else -1.0
        for i in range(self.parent_count, 0, -1):
            var parent = self.memory[i]
            if parent.direction != direction:
                continue
            var parent_origin = parent.positive if direction == 1 else parent.negative
            var current = self.trial.origin.reversal
            var comparison = parent_origin.reversal.strain - (
                current.strain - (current.stress - parent_origin.reversal.stress) / self.modulus
            )
            if sign * comparison < -_small:
                var stress = self._stress(
                    strain,
                    parent_origin,
                    parent.isotropic_adjustment,
                    parent.kinematic_adjustment,
                    False,
                )
                if sign * stress < sign * self.trial.point.stress:
                    self.trial.origin = parent_origin
                    self.trial.isotropic_adjustment = parent.isotropic_adjustment
                    self.trial.kinematic_adjustment = parent.kinematic_adjustment
                    self._evaluate_current_curve(strain, True)
                    self.parent_count = i
            break

    def commit(mut self):
        self.committed = self.trial
        if not self.memory_enabled:
            return
        var parent = self.memory[self.parent_count]
        var direction = self.trial.direction
        var reversal = self.trial.origin.reversal.strain
        var active_origin = self.positive_origin if direction == 1 else self.negative_origin
        if (
            abs(self.positive_origin.reversal.strain - parent.positive.reversal.strain)
            > _small / 10.0
            or abs(self.negative_origin.reversal.strain - parent.negative.reversal.strain)
            > _small / 10.0
            or direction != parent.direction
        ):
            if (direction == 1 or direction == 2) and reversal == active_origin.reversal.strain:
                if abs(self.trial.point.strain - reversal) > 2.0 * self.yield_stress / self.modulus:
                    self.parent_count += 1
                    var memory = Steel4Memory(
                        direction,
                        self.positive_origin,
                        self.negative_origin,
                        self.trial.isotropic_adjustment,
                        self.trial.kinematic_adjustment,
                    )
                    if self.parent_count == len(self.memory):
                        self.memory.append(memory)
                    else:
                        self.memory[self.parent_count] = memory

    def revert(mut self):
        self.trial = self.committed
