from std.collections import List
from std.math import isfinite

from simd_math import pow_nonneg, simd_pow_nonneg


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
        # With the default isotropic parameters, finite positive demand
        # produces +0 through both power calls.
        if (
            self.isotropic_ratio == 0.0
            and self.saturated_ratio == 0.0
            and self.isotropic_shape == 1.0
            and self.isotropic_radius == 50.0
            and isfinite(strain_ratio)
        ):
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
    # The flat fiber bank reads these first three Float64 slots directly.
    var point: Steel4Point
    var tangent: Float64
    var direction: Int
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


struct Steel4Parents(Defaultable, ImplicitlyCopyable, Movable):
    var positive_origin: Steel4Origin
    var negative_origin: Steel4Origin
    var curves: List[Steel4Memory]
    var count: Int

    def __init__(out self):
        var zero = Self.empty_curve()
        self.positive_origin = zero.positive
        self.negative_origin = zero.negative
        self.curves = []
        self.count = 0

    def __init__(out self, *, copy: Self):
        self.positive_origin = copy.positive_origin
        self.negative_origin = copy.negative_origin
        self.curves = copy.curves.copy()
        self.count = copy.count

    @staticmethod
    def empty_curve() -> Steel4Memory:
        var zero = Steel4Point(0.0, 0.0)
        var origin = Steel4Origin(zero, zero)
        return Steel4Memory(0, origin, origin, 0.0, 0.0)


struct Steel4Parameters(ImplicitlyCopyable, Movable):
    var positive: Steel4Side
    var negative: Steel4Side
    var modulus: Float64
    var yield_stress: Float64
    var yield_strain: Float64
    var plateau_length: Float64
    var initial_stress: Float64
    var memory_enabled: Bool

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

    def initial_step(self) -> Steel4Step:
        var zero = Steel4Point(0.0, 0.0)
        var origin = Steel4Origin(zero, zero)
        return Steel4Step(
            Steel4Point(self.initial_stress / self.modulus, self.initial_stress),
            self.modulus,
            0,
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

    def _load_reversal(
        self,
        committed: Steel4Step,
        mut trial: Steel4Step,
        mut parents: Steel4Parents,
        direction: Int,
    ):
        var sign = 1.0 if direction == 1 else -1.0
        if sign * committed.point.strain <= sign * committed.ultimate_strain:
            trial.plastic_origin_shift += committed.point.strain - committed.ultimate_strain
        trial.previous_plastic_strain += committed.cycle_plastic_strain
        trial.cycle_plastic_strain = 0.0
        trial.direction = direction
        trial.origin.reversal = committed.point
        ref previous_side = (
            Pointer(to=self.negative) if direction == 1 else Pointer(to=self.positive)
        )[]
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
        if self.memory_enabled:
            if direction == 1:
                parents.positive_origin = trial.origin
            else:
                parents.negative_origin = trial.origin

    def _breakpoints(
        self, direction: Int, origin: Steel4Point, iso: Float64, kin: Float64, plastic: Float64
    ) -> Tuple[Steel4Point, Float64]:
        var positive = direction == 1
        var sign = 1.0 if positive else -1.0
        ref side = (Pointer(to=self.positive) if positive else Pointer(to=self.negative))[]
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
        self,
        mut trial: Steel4Step,
        strain: Float64,
        origin: Steel4Origin,
        iso: Float64,
        kin: Float64,
        save: Bool,
    ) -> Float64:
        var positive = trial.direction == 1
        var sign = 1.0 if positive else -1.0
        ref side = (Pointer(to=self.positive) if positive else Pointer(to=self.negative))[]
        var plastic = max(sign * (strain - trial.base_yield_strain), 0.0)
        var breakpoints = self._breakpoints(
            trial.direction, origin.unloaded, iso, kin, trial.previous_plastic_strain + plastic
        )
        var yield_point = breakpoints[0]
        var ultimate_strain = breakpoints[1]
        var relative_strain = strain - origin.reversal.strain
        var yield_ratio = relative_strain / (yield_point.strain - origin.reversal.strain)
        var ultimate_ratio = relative_strain / (ultimate_strain - origin.reversal.strain)
        var extreme = trial.max_strain if positive else trial.min_strain
        var demand = abs((extreme - trial.base_yield_strain) / self.yield_strain)
        var radius = side.initial_radius * (
            1.0 - (side.radius_reduction * demand) / (side.radius_shift + demand)
        )
        # Each lane follows the scalar power arithmetic for its own curve.
        comptime Pair = SIMD[DType.float64, 2]
        var radii = Pair(side.ultimate_radius, radius)
        var ratios = Pair(abs(ultimate_ratio), abs(yield_ratio))
        var denominator = simd_pow_nonneg[2](
            Pair(1.0) + simd_pow_nonneg[2](ratios, radii), Pair(1.0) / radii
        )
        var nonlinear = (
            side.kinematic_ratio / denominator[0] + (1.0 - side.kinematic_ratio) / denominator[1]
        )
        var stress = (yield_point.stress - origin.reversal.stress) * yield_ratio * nonlinear
        stress += origin.reversal.stress
        if save:
            trial.yield_point = yield_point
            trial.ultimate_strain = ultimate_strain
            trial.cycle_plastic_strain = plastic
        return stress

    def _evaluate_current_curve(self, mut trial: Steel4Step, strain: Float64, merged: Bool):
        var origin = trial.origin
        var iso = trial.isotropic_adjustment
        var kin = trial.kinematic_adjustment
        var stress = self._stress(trial, strain, origin, iso, kin, True)
        var increment = stress - self._stress(
            trial, strain - _tangent_increment, origin, iso, kin, merged
        )
        trial.point.stress = stress
        trial.tangent = increment / _tangent_increment

    def evaluate(
        self,
        committed: Steel4Step,
        mut trial: Steel4Step,
        mut parents: Steel4Parents,
        strain: Float64,
    ) -> Tuple[Float64, Float64, Float64]:
        var previous_cycle_plastic_strain = trial.cycle_plastic_strain
        trial = committed
        trial.cycle_plastic_strain = previous_cycle_plastic_strain
        var strain_with_offset = strain + self.initial_stress / self.modulus
        trial.point.strain = strain_with_offset
        var increment = strain_with_offset - committed.point.strain
        if trial.direction == 0 or trial.direction == 3:
            if abs(increment) < _small:
                trial.tangent = self.modulus
                trial.point.stress = self.initial_stress
                trial.direction = 3
                return (strain_with_offset, self.initial_stress, self.modulus)
            if increment < 0.0:
                trial.direction = 2
                trial.yield_point = Steel4Point(-self.yield_strain, -self.yield_stress)
                trial.base_yield_strain = -self.yield_strain
                trial.min_strain = -self.yield_strain
            else:
                trial.direction = 1
                trial.yield_point = Steel4Point(self.yield_strain, self.yield_stress)
                trial.base_yield_strain = self.yield_strain
                trial.max_strain = self.yield_strain
            trial.origin.unloaded = Steel4Point(0.0, 0.0)
        if (trial.direction == 2 and increment > 0.0) or (trial.direction == 1 and increment < 0.0):
            self._load_reversal(committed, trial, parents, 3 - trial.direction)
            var breakpoints = self._breakpoints(
                trial.direction,
                trial.origin.unloaded,
                trial.isotropic_adjustment,
                trial.kinematic_adjustment,
                trial.previous_plastic_strain,
            )
            trial.base_yield_strain = breakpoints[0].strain
        self._evaluate_current_curve(trial, strain_with_offset, False)
        if self.memory_enabled:
            self._check_parent_curve(trial, parents, strain_with_offset)
        return (strain_with_offset, trial.point.stress, trial.tangent)

    def _check_parent_curve(
        self, mut trial: Steel4Step, mut parents: Steel4Parents, strain: Float64
    ):
        var direction = trial.direction
        var sign = 1.0 if direction == 1 else -1.0
        for i in range(parents.count, 0, -1):
            ref parent = parents.curves[i - 1]
            if parent.direction != direction:
                continue
            var parent_origin = parent.positive if direction == 1 else parent.negative
            var current = trial.origin.reversal
            var comparison = parent_origin.reversal.strain - (
                current.strain - (current.stress - parent_origin.reversal.stress) / self.modulus
            )
            if sign * comparison < -_small:
                var stress = self._stress(
                    trial,
                    strain,
                    parent_origin,
                    parent.isotropic_adjustment,
                    parent.kinematic_adjustment,
                    False,
                )
                if sign * stress < sign * trial.point.stress:
                    trial.origin = parent_origin
                    trial.isotropic_adjustment = parent.isotropic_adjustment
                    trial.kinematic_adjustment = parent.kinematic_adjustment
                    self._evaluate_current_curve(trial, strain, True)
                    parents.count = i
            break

    def commit_parent(self, trial: Steel4Step, mut parents: Steel4Parents):
        if not self.memory_enabled:
            return
        var parent_direction = 0
        var parent_positive_strain = 0.0
        var parent_negative_strain = 0.0
        if parents.count > 0:
            ref parent = parents.curves[parents.count - 1]
            parent_direction = parent.direction
            parent_positive_strain = parent.positive.reversal.strain
            parent_negative_strain = parent.negative.reversal.strain

        var direction = trial.direction
        var reversal = trial.origin.reversal.strain
        var active_reversal = (
            parents.positive_origin.reversal.strain if direction
            == 1 else parents.negative_origin.reversal.strain
        )
        if (
            abs(parents.positive_origin.reversal.strain - parent_positive_strain) > _small / 10.0
            or abs(parents.negative_origin.reversal.strain - parent_negative_strain) > _small / 10.0
            or direction != parent_direction
        ):
            if (direction == 1 or direction == 2) and reversal == active_reversal:
                if abs(trial.point.strain - reversal) > 2.0 * self.yield_stress / self.modulus:
                    var entry = Steel4Memory(
                        direction,
                        parents.positive_origin,
                        parents.negative_origin,
                        trial.isotropic_adjustment,
                        trial.kinematic_adjustment,
                    )
                    if parents.count == len(parents.curves):
                        parents.curves.append(entry)
                    else:
                        parents.curves[parents.count] = entry
                    parents.count += 1


struct Steel4History(ImplicitlyCopyable, Movable):
    var parameters: Steel4Parameters
    var trial: Steel4Step
    var committed: Steel4Step
    var parents: Steel4Parents

    def __init__(out self, *, copy: Self):
        self.parameters = copy.parameters
        self.trial = copy.trial
        self.committed = copy.committed
        self.parents = copy.parents

    def __init__(out self, values: List[Float64]):
        self.parameters = Steel4Parameters(values)
        self.committed = self.parameters.initial_step()
        self.trial = self.committed
        self.parents = Steel4Parents()

    def evaluate(mut self, strain: Float64) -> Tuple[Float64, Float64, Float64]:
        return self.parameters.evaluate(self.committed, self.trial, self.parents, strain)

    def commit(mut self):
        self.committed = self.trial
        self.parameters.commit_parent(self.trial, self.parents)

    def revert(mut self):
        self.trial = self.committed
