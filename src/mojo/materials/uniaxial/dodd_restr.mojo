from std.os import abort
from std.ffi import external_call

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


comptime RestrPair = SIMD[DType.float64, 2]
comptime RestrPoints = SIMD[DType.float64, 32]


def _pow(base: Float64, power: Float64) -> Float64:
    return external_call["pow", Float64](base, power)


def _log(value: Float64) -> Float64:
    return external_call["log", Float64](value)


def _log10(value: Float64) -> Float64:
    return external_call["log10", Float64](value)


def _exp(value: Float64) -> Float64:
    return external_call["exp", Float64](value)


def _residual(
    ratio: Float64, power: Float64, linear: Float64, constant: Float64, denominator: Float64
) -> Float64:
    var shape = 1.0 - ratio
    shape = 1.0 - _pow(shape, 2.0)
    return _pow(shape, power) - (ratio * linear + constant) / denominator


def _bracketed_ratio(
    power: Float64, linear: Float64, constant: Float64, denominator: Float64
) -> Float64:
    var low = 0.0
    var low_residual = _residual(low, power, linear, constant, denominator)
    var high = 0.001
    var high_residual = _residual(high, power, linear, constant, denominator)
    for i in range(2, 1001):
        if not (low_residual * high_residual > 0.0):
            break
        high = 0.001 * Float64(i)
        high_residual = _residual(high, power, linear, constant, denominator)
    if low_residual * high_residual > 0.0:
        abort("DoddRestr could not bracket the Bauschinger curve")
    if abs(low_residual) < 1.0e-9:
        return low
    if abs(high_residual) < 1.0e-9:
        return high
    var ratio = (low + high) / 2.0
    for _ in range(10000):
        var residual = _residual(ratio, power, linear, constant, denominator)
        var product = low_residual * residual
        if product < 0.0:
            high = ratio
        elif product > 0.0:
            low = ratio
            low_residual = residual
        if not (high - low > 1.0e-10 and abs(residual) > 1.0e-4):
            return ratio
        ratio = (low + high) / 2.0
    abort("DoddRestr exceeded the Bauschinger bisection iteration limit")


def _curve_ratio(
    power: Float64,
    linear: Float64,
    constant: Float64,
    denominator: Float64,
    jacobian_denominator: Float64,
    jacobian_numerator: Float64,
) -> Float64:
    var ratio = 0.1
    for i in range(10):
        var residual = _residual(ratio, power, linear, constant, denominator)
        if i == 9:
            break
        if abs(residual) <= 1.0e-9:
            return ratio
        var offset = ratio - 1.0
        var jacobian = -jacobian_numerator / jacobian_denominator - power * _pow(
            1.0 - _pow(offset, 2.0), power - 1.0
        ) * (2.0 * ratio - 2.0)
        ratio += -residual / jacobian
        if ratio < 0.0:
            break
    return _bracketed_ratio(power, linear, constant, denominator)


@fieldwise_init
struct DoddRestrStep(ImplicitlyCopyable):
    var engineering_strain: Float64
    var engineering_stress: Float64
    var yield_stage: Float64
    var region: Float64
    # Six natural-coordinate points hold strain, stress, and tangent in that order.
    # The first two are the tensile and compressive extremes. The other four
    # retain minor and simple reversal points used by the numbered regions.
    var points: RestrPoints
    var origins: RestrPair
    var maximum_shift: Float64
    var natural_tangent: Float64
    var lost_envelope: RestrPair
    var simple_reversal: Float64
    var damage: Float64

    @staticmethod
    def initial(modulus: Float64) -> Self:
        return Self(
            0.0,
            0.0,
            0.0,
            0.0,
            RestrPoints(0.0),
            RestrPair(0.0),
            0.0,
            modulus,
            RestrPair(0.0),
            0.0,
            0.0,
        )


struct DoddRestrTrial:
    var step: DoddRestrStep
    var engineering_strain: Float64
    var natural_strain: Float64
    var previous_strain: Float64
    var previous_stress: Float64
    var previous_tangent: Float64
    var natural_stress: Float64
    var natural_tangent: Float64
    var engineering_tangent: Float64
    var unloading_modulus: Float64
    var shifted_ultimate: RestrPair
    var modulus: Float64
    var yield_stress: Float64
    var hardening_strain: Float64
    var hardening_stress: Float64
    var intermediate_strain: Float64
    var intermediate_stress: Float64
    var ultimate_strain: Float64
    var ultimate_stress: Float64
    var ultimate_tangent: Float64
    var major_power: Float64
    var minor_power: Float64
    var fatigue_scale: Float64
    var fatigue_exponent: Float64
    var fatigue_limit: Float64

    def __init__(
        out self,
        definition: UniMaterialDefinition,
        committed: DoddRestrStep,
        engineering_strain: Float64,
        previous_engineering_tangent: Float64,
    ):
        self.step = committed
        self.engineering_strain = engineering_strain
        self.natural_strain = _log(1.0 + engineering_strain)
        self.previous_strain = _log(1.0 + committed.engineering_strain)
        self.previous_stress = committed.engineering_stress * (1.0 + committed.engineering_strain)
        self.previous_tangent = committed.natural_tangent
        self.natural_stress = self.previous_stress
        self.natural_tangent = self.previous_tangent
        self.engineering_tangent = previous_engineering_tangent
        self.modulus = definition.p0
        self.yield_stress = definition.p1
        self.unloading_modulus = self.modulus
        if committed.yield_stage > 0.5:
            self.unloading_modulus *= 0.82 + 1.0 / (5.55 + 1000.0 * committed.maximum_shift)
        self.hardening_strain = _log(1.0 + definition.p2)
        self.hardening_stress = self.yield_stress * _exp(self.hardening_strain)
        self.intermediate_strain = _log(1.0 + definition.p3)
        self.intermediate_stress = definition.p4 * _exp(self.intermediate_strain)
        self.ultimate_strain = _log(1.0 + definition.p5)
        self.ultimate_stress = definition.p6 * _exp(self.ultimate_strain)
        self.ultimate_tangent = self.ultimate_stress
        self.shifted_ultimate = (
            RestrPair(self.ultimate_strain, -self.ultimate_strain) + committed.origins
        )
        self.major_power = definition.p7
        self.minor_power = definition.p8
        self.fatigue_scale = definition.p9
        self.fatigue_exponent = definition.p10
        self.fatigue_limit = definition.p11

    def bauschinger(
        mut self,
        major: Bool,
        direction: Float64,
        index: Int,
        start_strain: Float64,
        start_stress: Float64,
        target_strain: Float64,
        target_stress: Float64,
        target_tangent: Float64,
    ):
        var strain_range = target_strain - start_strain
        var stress_range = target_stress - start_stress
        var slope = target_tangent
        if strain_range != 0.0:
            slope = min(target_tangent, 0.8 * stress_range / strain_range)
        var power = self.minor_power
        if major:
            power = self.major_power
            if power <= 0.0:
                var projection = (
                    self.ultimate_stress * (direction - self.shifted_ultimate[index] + start_strain)
                    - start_stress
                )
                var span = self.ultimate_stress * (
                    2.0 - self.shifted_ultimate[0] + self.shifted_ultimate[1]
                )
                var scaled_strain = abs(
                    (0.2 * direction + self.step.origins[index] - start_strain) / 0.2
                )
                var omega = (0.001 + 0.00108 / (1.043 - scaled_strain)) / 0.18 * (
                    abs(projection / span) - 0.69
                ) + 0.085
                omega = max(0.05, min(0.085, omega))
                power = 56.689 * _pow(omega - 0.077, 2.0) - 4.921 * (omega - 0.077) + 0.1
        var modulus = self.unloading_modulus
        var offset = self.natural_strain - start_strain
        var linear = stress_range - modulus * strain_range
        var constant = (modulus - slope) * offset
        var denominator = stress_range - slope * strain_range
        if denominator == 0.0:
            abort("DoddRestr Bauschinger target has zero residual denominator")
        var ratio = _curve_ratio(
            power,
            linear,
            constant,
            denominator,
            stress_range + slope * (start_strain - target_strain),
            stress_range + modulus * (start_strain - target_strain),
        )
        self.natural_stress = ratio * linear + modulus * offset + start_stress
        if ratio < 0.0001 or (modulus - slope) / modulus < 0.01:
            self.natural_tangent = modulus
        else:
            var derivative = (
                2.0 * power * _pow(1.0 - _pow(1.0 - ratio, 2.0), power - 1.0) * (1.0 - ratio)
            )
            derivative = (
                derivative
                * denominator
                / ((strain_range * modulus - stress_range) / (modulus - slope))
            )
            self.natural_tangent = derivative * modulus / (derivative + modulus) + slope
        if self.natural_tangent < 0.0:
            self.natural_tangent = (self.natural_stress - self.previous_stress) / (
                self.natural_strain - self.previous_strain
            )

    def virgin_loading(mut self, origin: Float64):
        var strain = self.natural_strain
        var direction = 1.0 if strain >= origin else -1.0
        var distance = abs(strain - origin)
        var elastic_limit = self.yield_stress / self.modulus
        if distance >= 0.0 and distance < elastic_limit:
            self.natural_stress = self.modulus * strain
            self.natural_tangent = self.modulus
            self.step.yield_stage = 0.0
        elif distance >= elastic_limit and distance < self.hardening_strain:
            self.natural_stress = direction * self.yield_stress * _exp(strain)
            self.natural_tangent = self.yield_stress
            if self.step.yield_stage < 0.5:
                self.step.yield_stage = 1.0
        elif distance >= self.hardening_strain and distance <= self.ultimate_strain:
            var span = self.ultimate_strain - self.hardening_strain
            var plateau = (
                self.hardening_stress + self.ultimate_tangent * span - self.ultimate_stress
            )
            var mid_offset = self.ultimate_strain - self.intermediate_strain
            var power = _log10(
                (
                    self.intermediate_stress
                    + self.ultimate_tangent * mid_offset
                    - self.ultimate_stress
                )
                / plateau
            ) / _log10(mid_offset / span)
            var factor = direction * plateau
            var ratio = (self.ultimate_strain - direction * (strain - origin)) / span
            self.natural_stress = (
                factor * _pow(ratio, power)
                - self.ultimate_tangent * (direction * self.ultimate_strain - (strain - origin))
                + direction * self.ultimate_stress
            )
            self.natural_tangent = (
                self.ultimate_tangent
                + factor * power * _pow(ratio, power - 1.0) * (-1.0 * direction) / span
            )
            self.step.yield_stage = 2.0
        else:
            self.natural_stress = -self.ultimate_stress if strain < 0.0 else self.ultimate_stress
            self.natural_tangent = 0.0

    def evaluate(mut self) -> Tuple[DoddRestrStep, Float64, Float64]:
        if self.fatigue_limit > 1.0e-8 and self.step.damage < -99.0:
            return (self.step, 0.0, self.engineering_tangent)
        self.evaluate_curve()
        if self.fatigue_limit > 1.0e-8:
            var mean_stress = 0.5 * (self.natural_stress + self.previous_stress)
            if mean_stress > 0.0:
                var plastic_increment = (
                    self.natural_strain
                    - self.previous_strain
                    - (self.natural_stress - self.previous_stress) / self.unloading_modulus
                )
                var damage = _pow(
                    mean_stress * mean_stress / (2.0 * self.modulus * self.fatigue_scale),
                    self.fatigue_exponent,
                ) * abs(plastic_increment)
                self.step.damage = damage + self.step.damage
            if self.step.damage > self.fatigue_limit:
                self.natural_stress = 0.0
                self.step.damage = -100.0
        var conversion = _exp(self.natural_strain)
        var stress = self.natural_stress / conversion
        var tangent = (self.natural_tangent - self.natural_stress) * _exp(
            -2.0 * self.natural_strain
        )
        var strain = self.natural_strain
        if self.step.yield_stage > 0.5:
            if (
                strain < 0.0
                and strain <= self.step.points[3]
                and (strain + 0.002 < -self.step.maximum_shift)
            ):
                self.step.maximum_shift = abs(strain + 0.002)
            if (
                strain > 0.0
                and strain >= self.step.points[0]
                and (strain - 0.002 > self.step.maximum_shift)
            ):
                self.step.maximum_shift = strain - 0.002
        if self.step.yield_stage > 0.5 and self.step.yield_stage < 1.5 and self.step.region < 0.5:
            # These particular constants have default real precision in STEELDR.
            var unloading = self.modulus * (
                Float64(Float32(0.82))
                + 1.0 / (Float64(Float32(5.55)) + 1000.0 * self.step.maximum_shift)
            )
            self.step.origins[1] = self.step.points[0] - self.step.points[1] / unloading
            self.step.origins[0] = self.step.points[3] - self.step.points[4] / unloading
        self.step.engineering_strain = self.engineering_strain
        self.step.engineering_stress = stress
        self.step.natural_tangent = self.natural_tangent
        return (self.step, stress, tangent)

    def evaluate_curve(mut self):
        var direction: Float64
        var direction_index: Int
        var rejoin_strain: Float64
        var rejoin_stress: Float64
        var rejoin_tangent: Float64
        var start_strain: Float64
        var start_stress: Float64
        if (
            self.natural_strain >= self.step.points[0]
            or self.natural_strain <= self.step.points[3]
            or self.natural_strain >= self.shifted_ultimate[0]
            or (self.natural_strain <= self.shifted_ultimate[1])
        ):
            var backbone_origin: Float64
            if (
                self.natural_strain >= self.step.points[0]
                or self.natural_strain >= self.shifted_ultimate[0]
            ):
                backbone_origin = self.step.origins[0]
                if self.step.lost_envelope[0] > 0.5:
                    direction = 1.0
                    direction_index = 1
                    start_strain = (
                        self.step.points[3] + direction * self.yield_stress / self.unloading_modulus
                    )
                    start_stress = self.step.points[4] + direction * self.yield_stress
                    self.shifted_ultimate[direction_index - 1] = (
                        direction * self.ultimate_strain + self.step.origins[direction_index - 1]
                    )
                    rejoin_strain = self.shifted_ultimate[direction_index - 1]
                    rejoin_stress = direction * self.ultimate_stress
                    rejoin_tangent = self.ultimate_tangent
                    if self.natural_strain >= self.shifted_ultimate[direction_index - 1]:
                        self.natural_stress = direction * self.ultimate_stress
                        self.natural_tangent = self.ultimate_tangent
                        self.shifted_ultimate[direction_index - 1] = self.natural_strain
                        self.step.origins[direction_index - 1] = (
                            self.shifted_ultimate[direction_index - 1]
                            - direction * self.ultimate_strain
                        )
                    else:
                        self.bauschinger(
                            True,
                            direction,
                            direction_index - 1,
                            start_strain,
                            start_stress,
                            rejoin_strain,
                            rejoin_stress,
                            rejoin_tangent,
                        )
                else:
                    self.virgin_loading(backbone_origin)
                    if self.natural_strain >= self.shifted_ultimate[0]:
                        self.natural_stress = self.ultimate_stress
                        self.natural_tangent = self.ultimate_tangent
                        self.shifted_ultimate[0] = self.natural_strain
                        self.step.origins[0] = self.shifted_ultimate[0] - self.ultimate_strain
            else:
                backbone_origin = self.step.origins[1]
                if self.step.lost_envelope[1] > 0.5:
                    direction = -1.0
                    direction_index = 2
                    start_strain = (
                        self.step.points[0] + direction * self.yield_stress / self.unloading_modulus
                    )
                    start_stress = self.step.points[1] + direction * self.yield_stress
                    self.shifted_ultimate[direction_index - 1] = (
                        direction * self.ultimate_strain + self.step.origins[direction_index - 1]
                    )
                    rejoin_strain = self.shifted_ultimate[direction_index - 1]
                    rejoin_stress = direction * self.ultimate_stress
                    rejoin_tangent = self.ultimate_tangent
                    if self.natural_strain <= self.shifted_ultimate[direction_index - 1]:
                        self.natural_stress = direction * self.ultimate_stress
                        self.natural_tangent = self.ultimate_tangent
                    else:
                        self.bauschinger(
                            True,
                            direction,
                            direction_index - 1,
                            start_strain,
                            start_stress,
                            rejoin_strain,
                            rejoin_stress,
                            rejoin_tangent,
                        )
                else:
                    self.virgin_loading(backbone_origin)
                    if self.natural_strain <= self.shifted_ultimate[1]:
                        self.natural_stress = -self.ultimate_stress
                        self.natural_tangent = self.ultimate_tangent
                        self.shifted_ultimate[1] = self.natural_strain
                        self.step.origins[1] = self.shifted_ultimate[1] + self.ultimate_strain
            self.step.region = 0.0
            self.step.points[6] = 0.0
            self.step.points[7] = 0.0
            self.step.points[8] = 0.0
            self.step.points[9] = 0.0
            self.step.points[10] = 0.0
            self.step.points[11] = 0.0
            self.step.points[12] = 0.0
            self.step.points[13] = 0.0
            self.step.points[14] = 0.0
            if (
                self.natural_strain > self.step.points[0]
                or self.natural_strain >= self.shifted_ultimate[0]
            ):
                self.step.points[0] = self.natural_strain
                self.step.points[1] = self.natural_stress
                self.step.points[2] = self.natural_tangent
            if (
                self.natural_strain < self.step.points[3]
                or self.natural_strain <= self.shifted_ultimate[1]
            ):
                self.step.points[3] = self.natural_strain
                self.step.points[4] = self.natural_stress
                self.step.points[5] = self.natural_tangent
        elif (
            self.natural_strain < self.step.points[0] and self.natural_strain > self.step.points[3]
        ):
            if self.step.region < 0.5:
                if self.step.yield_stage < 0.5:
                    self.natural_stress = self.modulus * self.natural_strain
                    self.natural_tangent = self.modulus
                    if self.natural_strain > self.step.points[0]:
                        self.step.points[0] = self.natural_strain
                        self.step.points[1] = self.natural_stress
                        self.step.points[2] = self.natural_tangent
                    if self.natural_strain < self.step.points[3]:
                        self.step.points[3] = self.natural_strain
                        self.step.points[4] = self.natural_stress
                        self.step.points[5] = self.natural_tangent
                else:
                    var reversal_strain: Float64
                    var reversal_stress: Float64
                    if self.step.yield_stage < 1.5:
                        var opposite_index: Int
                        if (
                            self.previous_strain < self.step.points[0]
                            and self.previous_strain > self.step.points[3]
                        ):
                            if self.step.points[13] > 0.0:
                                direction = -1.0
                                direction_index = 2
                                opposite_index = 1
                                self.step.region = 1.0
                            else:
                                direction = 1.0
                                direction_index = 1
                                opposite_index = 2
                                self.step.region = 2.0
                        else:
                            self.step.points[12] = self.previous_strain
                            self.step.points[13] = self.previous_stress
                            self.step.points[14] = self.previous_tangent
                            if self.previous_stress > 0.0:
                                direction = -1.0
                                direction_index = 2
                                opposite_index = 1
                                self.step.region = 1.0
                            else:
                                direction = 1.0
                                direction_index = 1
                                opposite_index = 2
                                self.step.region = 2.0
                        reversal_strain = self.step.points[12]
                        reversal_stress = self.step.points[13]
                        rejoin_strain = self.step.points[
                            (opposite_index - 1) * 3 + 0
                        ] + direction * (
                            self.step.origins[1]
                            - self.step.origins[0]
                            + 2.0 * self.yield_stress / self.unloading_modulus
                        )
                        rejoin_stress = direction * self.yield_stress * _exp(rejoin_strain)
                        rejoin_tangent = self.yield_stress
                        if direction < 0.0:
                            self.step.points[3] = rejoin_strain
                            self.step.points[4] = rejoin_stress
                            self.step.points[5] = self.yield_stress
                        else:
                            self.step.points[0] = rejoin_strain
                            self.step.points[1] = rejoin_stress
                            self.step.points[2] = self.yield_stress
                        self.shifted_ultimate[direction_index - 1] = (
                            direction * self.ultimate_strain
                            + self.step.origins[direction_index - 1]
                        )
                        start_strain = (
                            reversal_strain + direction * self.yield_stress / self.unloading_modulus
                        )
                        start_stress = reversal_stress + direction * self.yield_stress
                        if abs(self.natural_strain - reversal_strain) <= abs(
                            start_strain - reversal_strain
                        ):
                            self.natural_stress = reversal_stress + self.unloading_modulus * (
                                self.natural_strain - reversal_strain
                            )
                        else:
                            self.bauschinger(
                                False,
                                direction,
                                direction_index - 1,
                                start_strain,
                                start_stress,
                                rejoin_strain,
                                rejoin_stress,
                                rejoin_tangent,
                            )
                        if self.natural_strain > self.step.points[0]:
                            self.step.points[0] = self.natural_strain
                            self.step.points[1] = self.natural_stress
                            self.step.points[2] = self.natural_tangent
                        if self.natural_strain < self.step.points[3]:
                            self.step.points[3] = self.natural_strain
                            self.step.points[4] = self.natural_stress
                            self.step.points[5] = self.natural_tangent
                    elif self.step.yield_stage > 1.5:
                        self.step.points[12] = self.previous_strain
                        self.step.points[13] = self.previous_stress
                        self.step.points[14] = self.previous_tangent
                        if self.natural_strain < self.previous_strain:
                            direction = -1.0
                            direction_index = 2
                            self.step.region = 1.0
                            self.step.lost_envelope[1] = 1.0
                            self.step.points[0] = self.previous_strain
                            self.step.points[1] = self.previous_stress
                            self.step.points[2] = self.previous_tangent
                        else:
                            direction = 1.0
                            direction_index = 1
                            self.step.region = 2.0
                            self.step.lost_envelope[0] = 1.0
                            self.step.points[3] = self.previous_strain
                            self.step.points[4] = self.previous_stress
                            self.step.points[5] = self.previous_tangent
                        reversal_strain = self.previous_strain
                        reversal_stress = self.previous_stress
                        self.step.origins[direction_index - 1] = (
                            reversal_strain + direction * reversal_stress / self.unloading_modulus
                        )
                        self.shifted_ultimate[direction_index - 1] = (
                            direction * self.ultimate_strain
                            + self.step.origins[direction_index - 1]
                        )
                        start_strain = (
                            reversal_strain + direction * self.yield_stress / self.unloading_modulus
                        )
                        start_stress = reversal_stress + direction * self.yield_stress
                        rejoin_strain = self.shifted_ultimate[direction_index - 1]
                        rejoin_stress = direction * self.ultimate_stress
                        rejoin_tangent = self.ultimate_tangent
                        if abs(self.natural_strain - reversal_strain) <= abs(
                            start_strain - reversal_strain
                        ):
                            self.natural_stress = reversal_stress + self.unloading_modulus * (
                                self.natural_strain - reversal_strain
                            )
                            self.natural_tangent = self.unloading_modulus
                        else:
                            self.bauschinger(
                                True,
                                direction,
                                direction_index - 1,
                                start_strain,
                                start_stress,
                                rejoin_strain,
                                rejoin_stress,
                                rejoin_tangent,
                            )
            elif self.step.region > 0.5 and self.step.region < 1.5:
                self.major_compression()
            elif self.step.region > 1.5 and self.step.region < 2.5:
                self.major_tension()
            elif self.step.region > 2.5 and self.step.region < 3.5:
                if self.natural_strain < self.step.points[6]:
                    abort("DoddRestr encountered an invalid reversal state")
                if (
                    self.natural_strain > self.step.points[12]
                    and self.natural_strain <= self.step.points[0]
                ):
                    self.step.points[12] = self.step.points[3]
                    self.step.points[13] = self.step.points[4]
                    self.step.points[14] = self.step.points[5]
                    self.step.points[9] = 0.0
                    self.step.points[10] = 0.0
                    self.step.points[11] = 0.0
                    self.step.region = 2.0
                    self.major_tension()
                else:
                    self.minor_compression()
            elif self.step.region > 3.5 and self.step.region < 4.5:
                if self.natural_strain > self.step.points[6]:
                    abort("DoddRestr encountered an invalid reversal state")
                if (
                    self.natural_strain < self.step.points[12]
                    and self.natural_strain >= self.step.points[3]
                ):
                    self.step.points[12] = self.step.points[0]
                    self.step.points[13] = self.step.points[1]
                    self.step.points[14] = self.step.points[2]
                    self.step.points[9] = 0.0
                    self.step.points[10] = 0.0
                    self.step.points[11] = 0.0
                    self.step.region = 1.0
                    self.major_compression()
                else:
                    self.minor_tension()
            elif self.step.region > 4.5 and self.step.region < 5.5:
                if (
                    self.natural_strain > self.step.points[9]
                    and self.natural_strain <= self.step.points[0]
                ):
                    self.step.points[12] = self.step.points[3]
                    self.step.points[13] = self.step.points[4]
                    self.step.points[14] = self.step.points[5]
                    self.step.points[9] = 0.0
                    self.step.points[10] = 0.0
                    self.step.points[11] = 0.0
                    self.step.region = 2.0
                    self.step.simple_reversal = 0.0
                    self.major_tension()
                else:
                    self.simple_compression_after_positive_minor()
            elif self.step.region > 5.5 and self.step.region < 6.5:
                if (
                    self.natural_strain < self.step.points[9]
                    and self.natural_strain >= self.step.points[3]
                ):
                    self.step.points[12] = self.step.points[0]
                    self.step.points[13] = self.step.points[1]
                    self.step.points[14] = self.step.points[2]
                    self.step.points[9] = 0.0
                    self.step.points[10] = 0.0
                    self.step.points[11] = 0.0
                    self.step.region = 1.0
                    self.step.simple_reversal = 0.0
                    self.major_compression()
                elif (
                    self.natural_strain > self.step.points[12]
                    and self.natural_strain < self.step.points[0]
                ) and self.step.simple_reversal < 0.5:
                    self.step.points[12] = self.step.points[9]
                    self.step.points[13] = self.step.points[10]
                    self.step.points[14] = self.step.points[11]
                    self.step.region = 4.0
                    self.step.simple_reversal = 0.0
                    self.minor_tension()
                else:
                    self.simple_compression_after_negative_minor()
            elif self.step.region > 6.5 and self.step.region < 7.5:
                if (
                    self.natural_strain > self.step.points[9]
                    and self.natural_strain <= self.step.points[0]
                ):
                    self.step.points[12] = self.step.points[3]
                    self.step.points[13] = self.step.points[4]
                    self.step.points[14] = self.step.points[5]
                    self.step.points[9] = 0.0
                    self.step.points[10] = 0.0
                    self.step.points[11] = 0.0
                    self.step.region = 2.0
                    self.step.simple_reversal = 0.0
                    self.major_tension()
                elif (
                    self.natural_strain < self.step.points[15]
                    and self.natural_strain > self.step.points[3]
                    and (self.step.simple_reversal < 0.5)
                ):
                    self.step.points[12] = self.step.points[9]
                    self.step.points[13] = self.step.points[10]
                    self.step.points[14] = self.step.points[11]
                    self.step.region = 3.0
                    self.step.simple_reversal = 0.0
                    self.minor_compression()
                else:
                    self.simple_tension_after_positive_minor()
            elif self.step.region > 7.5 and self.step.region < 8.5:
                if (
                    self.natural_strain < self.step.points[9]
                    and self.natural_strain >= self.step.points[3]
                ):
                    self.step.points[12] = self.step.points[0]
                    self.step.points[13] = self.step.points[1]
                    self.step.points[14] = self.step.points[2]
                    self.step.points[9] = 0.0
                    self.step.points[10] = 0.0
                    self.step.points[11] = 0.0
                    self.step.region = 1.0
                    self.step.simple_reversal = 0.0
                    self.major_compression()
                else:
                    self.simple_tension_after_negative_minor()
            else:
                abort("DoddRestr encountered an invalid reversal state")

    def major_compression(mut self):
        var direction: Float64 = -1.0
        var direction_index: Int = 2
        var opposite_index: Int = 1
        var rejoin_strain: Float64
        var rejoin_stress: Float64
        var rejoin_tangent: Float64
        var start_strain: Float64
        var start_stress: Float64
        if self.step.yield_stage < 1.5:
            if self.step.yield_stage < 0.5:
                abort("DoddRestr encountered an invalid reversal state")
            if self.natural_strain - self.previous_strain <= 0.0:
                self.shifted_ultimate[direction_index - 1] = (
                    direction * self.ultimate_strain + self.step.origins[direction_index - 1]
                )
                start_strain = (
                    self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
                )
                start_stress = self.step.points[13] + direction * self.yield_stress
                if (
                    self.step.points[12] - self.natural_strain
                    <= self.step.points[12] - start_strain
                ):
                    self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                        self.natural_strain - self.step.points[12]
                    )
                    self.natural_tangent = self.unloading_modulus
                else:
                    rejoin_strain = self.step.points[(opposite_index - 1) * 3 + 0] + direction * (
                        self.step.origins[1]
                        - self.step.origins[0]
                        + 2.0 * self.yield_stress / self.unloading_modulus
                    )
                    rejoin_stress = direction * self.yield_stress * _exp(rejoin_strain)
                    rejoin_tangent = self.yield_stress
                    self.bauschinger(
                        False,
                        direction,
                        direction_index - 1,
                        start_strain,
                        start_stress,
                        rejoin_strain,
                        rejoin_stress,
                        rejoin_tangent,
                    )
            else:
                start_strain = (
                    self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
                )
                if (
                    self.step.points[12] - self.previous_strain
                    <= self.step.points[12] - start_strain
                    and self.step.points[12] - self.natural_strain
                    <= self.step.points[12] - start_strain
                ):
                    self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                        self.natural_strain - self.step.points[12]
                    )
                    self.natural_tangent = self.unloading_modulus
                else:
                    self.step.points[6] = self.step.points[12]
                    self.step.points[7] = self.step.points[13]
                    self.step.points[8] = self.step.points[14]
                    self.step.points[9] = self.previous_strain
                    self.step.points[10] = self.previous_stress
                    self.step.points[11] = self.previous_tangent
                    self.step.points[12] = self.previous_strain
                    self.step.points[13] = self.previous_stress
                    self.step.points[14] = self.previous_tangent
                    self.step.region = 4.0
                    self.minor_tension()
        else:
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            if self.natural_strain <= self.previous_strain:
                self.shifted_ultimate[direction_index - 1] = (
                    direction * self.ultimate_strain + self.step.origins[direction_index - 1]
                )
                start_strain = (
                    self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
                )
                start_stress = self.step.points[13] + direction * self.yield_stress
                rejoin_strain = self.shifted_ultimate[direction_index - 1]
                rejoin_stress = direction * self.ultimate_stress
                rejoin_tangent = self.ultimate_tangent
                if (
                    self.step.points[12] - self.natural_strain
                    <= self.step.points[12] - start_strain
                ):
                    self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                        self.natural_strain - self.step.points[12]
                    )
                    self.natural_tangent = self.unloading_modulus
                else:
                    self.bauschinger(
                        True,
                        direction,
                        direction_index - 1,
                        start_strain,
                        start_stress,
                        rejoin_strain,
                        rejoin_stress,
                        rejoin_tangent,
                    )
            elif (
                self.step.points[12] - self.previous_strain <= self.step.points[12] - start_strain
                and self.step.points[12] - self.natural_strain
                <= self.step.points[12] - start_strain
            ):
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            elif self.step.points[13] - self.previous_stress >= 2.0 * self.yield_stress:
                self.step.points[12] = self.previous_strain
                self.step.points[13] = self.previous_stress
                self.step.points[14] = self.previous_tangent
                self.step.points[3] = self.previous_strain
                self.step.points[4] = self.previous_stress
                self.step.points[5] = self.previous_tangent
                self.step.region = 2.0
                direction = 1.0
                direction_index = 1
                self.step.origins[direction_index - 1] = (
                    self.previous_strain - direction * self.previous_stress / self.unloading_modulus
                )
                self.shifted_ultimate[direction_index - 1] = (
                    direction * self.ultimate_strain + self.step.origins[direction_index - 1]
                )
                self.step.origins[0] = (
                    self.previous_strain + self.previous_stress / self.unloading_modulus
                )
                self.shifted_ultimate[0] = self.step.origins[0] + self.ultimate_strain
                if self.step.lost_envelope[0] < 0.5:
                    self.step.lost_envelope[0] = 1.0
                self.major_tension()
            else:
                self.step.region = 4.0
                self.step.points[6] = self.step.points[12]
                self.step.points[7] = self.step.points[13]
                self.step.points[8] = self.step.points[14]
                self.step.points[9] = self.previous_strain
                self.step.points[10] = self.previous_stress
                self.step.points[11] = self.previous_tangent
                self.step.points[12] = self.previous_strain
                self.step.points[13] = self.previous_stress
                self.step.points[14] = self.previous_tangent
                self.minor_tension()

    def major_tension(mut self):
        var direction: Float64 = 1.0
        var direction_index: Int = 1
        var opposite_index: Int = 2
        var rejoin_strain: Float64
        var rejoin_stress: Float64
        var rejoin_tangent: Float64
        var start_strain: Float64
        var start_stress: Float64
        if self.step.yield_stage < 1.5:
            if self.step.yield_stage < 0.5:
                abort("DoddRestr encountered an invalid reversal state")
            if self.natural_strain >= self.previous_strain:
                self.shifted_ultimate[direction_index - 1] = (
                    direction * self.ultimate_strain + self.step.origins[direction_index - 1]
                )
                start_strain = (
                    self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
                )
                start_stress = self.step.points[13] + direction * self.yield_stress
                if (
                    self.step.points[12] - self.natural_strain
                    >= self.step.points[12] - start_strain
                ):
                    self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                        self.natural_strain - self.step.points[12]
                    )
                    self.natural_tangent = self.unloading_modulus
                else:
                    rejoin_strain = self.step.points[(opposite_index - 1) * 3 + 0] + direction * (
                        self.step.origins[1]
                        - self.step.origins[0]
                        + 2.0 * self.yield_stress / self.unloading_modulus
                    )
                    rejoin_stress = direction * self.yield_stress * _exp(rejoin_strain)
                    rejoin_tangent = self.yield_stress
                    self.bauschinger(
                        False,
                        direction,
                        direction_index - 1,
                        start_strain,
                        start_stress,
                        rejoin_strain,
                        rejoin_stress,
                        rejoin_tangent,
                    )
            else:
                start_strain = (
                    self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
                )
                if (
                    self.step.points[12] - self.previous_strain
                    >= self.step.points[12] - start_strain
                    and self.step.points[12] - self.natural_strain
                    >= self.step.points[12] - start_strain
                ):
                    self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                        self.natural_strain - self.step.points[12]
                    )
                    self.natural_tangent = self.unloading_modulus
                else:
                    self.step.points[6] = self.step.points[12]
                    self.step.points[7] = self.step.points[13]
                    self.step.points[8] = self.step.points[14]
                    self.step.points[9] = self.previous_strain
                    self.step.points[10] = self.previous_stress
                    self.step.points[11] = self.previous_tangent
                    self.step.points[12] = self.previous_strain
                    self.step.points[13] = self.previous_stress
                    self.step.points[14] = self.previous_tangent
                    self.step.region = 3.0
                    self.minor_compression()
        else:
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            if self.natural_strain >= self.previous_strain:
                self.shifted_ultimate[direction_index - 1] = (
                    direction * self.ultimate_strain + self.step.origins[direction_index - 1]
                )
                start_strain = (
                    self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
                )
                start_stress = self.step.points[13] + direction * self.yield_stress
                rejoin_strain = self.shifted_ultimate[direction_index - 1]
                rejoin_stress = direction * self.ultimate_stress
                rejoin_tangent = self.ultimate_tangent
                if (
                    self.step.points[12] - self.natural_strain
                    >= self.step.points[12] - start_strain
                ):
                    self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                        self.natural_strain - self.step.points[12]
                    )
                    self.natural_tangent = self.unloading_modulus
                else:
                    self.bauschinger(
                        True,
                        direction,
                        direction_index - 1,
                        start_strain,
                        start_stress,
                        rejoin_strain,
                        rejoin_stress,
                        rejoin_tangent,
                    )
            elif (
                self.step.points[12] - self.previous_strain >= self.step.points[12] - start_strain
                and self.step.points[12] - self.natural_strain
                >= self.step.points[12] - start_strain
            ):
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            elif self.previous_stress - self.step.points[13] >= 2.0 * self.yield_stress:
                self.step.points[12] = self.previous_strain
                self.step.points[13] = self.previous_stress
                self.step.points[14] = self.previous_tangent
                self.step.points[0] = self.previous_strain
                self.step.points[1] = self.previous_stress
                self.step.points[2] = self.previous_tangent
                if self.step.lost_envelope[1] < 0.5:
                    self.step.lost_envelope[1] = 1.0
                self.step.region = 1.0
                direction = -1.0
                direction_index = 2
                self.step.origins[direction_index - 1] = (
                    self.previous_strain + direction * self.previous_stress / self.unloading_modulus
                )
                self.shifted_ultimate[direction_index - 1] = (
                    direction * self.ultimate_strain + self.step.origins[direction_index - 1]
                )
                self.major_compression()
            else:
                self.step.points[6] = self.step.points[12]
                self.step.points[7] = self.step.points[13]
                self.step.points[8] = self.step.points[14]
                self.step.points[9] = self.previous_strain
                self.step.points[10] = self.previous_stress
                self.step.points[11] = self.previous_tangent
                self.step.points[12] = self.previous_strain
                self.step.points[13] = self.previous_stress
                self.step.points[14] = self.previous_tangent
                self.step.region = 3.0
                self.minor_compression()

    def minor_compression(mut self):
        var direction: Float64 = -1.0
        var direction_index: Int = 2
        var start_strain: Float64
        if self.natural_strain <= self.previous_strain:
            self.shifted_ultimate[direction_index - 1] = (
                direction * self.ultimate_strain + self.step.origins[direction_index - 1]
            )
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            var start_stress: Float64 = self.step.points[13] + direction * self.yield_stress
            var rejoin_strain: Float64 = self.step.points[6]
            var rejoin_stress: Float64 = self.step.points[7]
            var rejoin_tangent: Float64 = self.step.points[8]
            if self.step.points[12] - self.natural_strain <= self.step.points[12] - start_strain:
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                self.bauschinger(
                    False,
                    direction,
                    direction_index - 1,
                    start_strain,
                    start_stress,
                    rejoin_strain,
                    rejoin_stress,
                    rejoin_tangent,
                )
        else:
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            if (
                self.step.points[12] - self.previous_strain <= self.step.points[12] - start_strain
                and self.step.points[12] - self.natural_strain
                <= self.step.points[12] - start_strain
            ):
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                self.step.points[9] = self.step.points[12]
                self.step.points[10] = self.step.points[13]
                self.step.points[11] = self.step.points[14]
                self.step.points[15] = self.previous_strain
                self.step.points[16] = self.previous_stress
                self.step.points[17] = self.previous_tangent
                self.step.region = 7.0
                self.simple_tension_after_positive_minor()

    def minor_tension(mut self):
        var direction: Float64 = 1.0
        var direction_index: Int = 1
        var start_strain: Float64
        if self.natural_strain >= self.previous_strain:
            self.shifted_ultimate[direction_index - 1] = (
                direction * self.ultimate_strain + self.step.origins[direction_index - 1]
            )
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            var start_stress: Float64 = self.step.points[13] + direction * self.yield_stress
            var rejoin_strain: Float64 = self.step.points[6]
            var rejoin_stress: Float64 = self.step.points[7]
            var rejoin_tangent: Float64 = self.step.points[8]
            if self.step.points[12] - self.natural_strain >= self.step.points[12] - start_strain:
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                self.bauschinger(
                    False,
                    direction,
                    direction_index - 1,
                    start_strain,
                    start_stress,
                    rejoin_strain,
                    rejoin_stress,
                    rejoin_tangent,
                )
        else:
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            if (
                self.step.points[12] - self.previous_strain >= self.step.points[12] - start_strain
                and self.step.points[12] - self.natural_strain
                >= self.step.points[12] - start_strain
            ):
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                self.step.points[9] = self.step.points[12]
                self.step.points[10] = self.step.points[13]
                self.step.points[11] = self.step.points[14]
                self.step.points[12] = self.previous_strain
                self.step.points[13] = self.previous_stress
                self.step.points[14] = self.previous_tangent
                self.step.region = 6.0
                self.simple_compression_after_negative_minor()

    def simple_compression_after_positive_minor(mut self):
        var direction: Float64 = -1.0
        var direction_index: Int = 2
        var start_strain: Float64
        if self.natural_strain <= self.previous_strain:
            self.shifted_ultimate[direction_index - 1] = (
                direction * self.ultimate_strain + self.step.origins[direction_index - 1]
            )
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            var start_stress: Float64 = self.step.points[13] + direction * self.yield_stress
            var rejoin_strain: Float64 = self.step.points[6]
            var rejoin_stress: Float64 = self.step.points[7]
            var rejoin_tangent: Float64 = self.step.points[8]
            if self.step.points[12] - self.natural_strain <= self.step.points[12] - start_strain:
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                if self.step.simple_reversal > 0.5:
                    self.step.simple_reversal = 0.0
                    self.step.points[15] = 0.0
                    self.step.points[16] = 0.0
                    self.step.points[17] = 0.0
                self.bauschinger(
                    False,
                    direction,
                    direction_index - 1,
                    start_strain,
                    start_stress,
                    rejoin_strain,
                    rejoin_stress,
                    rejoin_tangent,
                )
        else:
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            if (
                self.step.points[12] - self.previous_strain <= self.step.points[12] - start_strain
                and self.step.points[12] - self.natural_strain
                <= self.step.points[12] - start_strain
                and (self.step.points[12] >= self.natural_strain)
            ):
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                if self.step.simple_reversal < 0.5:
                    self.step.points[15] = self.previous_strain
                    self.step.points[16] = self.previous_stress
                    self.step.points[17] = self.previous_tangent
                    self.step.simple_reversal = 1.0
                else:
                    self.step.points[12] = 0.0
                    self.step.points[13] = 0.0
                    self.step.points[14] = 0.0
                    self.step.simple_reversal = 0.0
                self.step.region = 7.0
                self.simple_tension_after_positive_minor()

    def simple_compression_after_negative_minor(mut self):
        var direction: Float64 = -1.0
        var direction_index: Int = 2
        var start_strain: Float64
        if self.natural_strain <= self.previous_strain:
            self.shifted_ultimate[direction_index - 1] = (
                direction * self.ultimate_strain + self.step.origins[direction_index - 1]
            )
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            var start_stress: Float64 = self.step.points[13] + direction * self.yield_stress
            var rejoin_strain: Float64 = self.step.points[9]
            var rejoin_stress: Float64 = self.step.points[10]
            var rejoin_tangent: Float64 = self.step.points[11]
            if self.step.points[12] - self.natural_strain <= self.step.points[12] - start_strain:
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                if self.step.simple_reversal > 0.5:
                    self.step.simple_reversal = 0.0
                    self.step.points[15] = 0.0
                    self.step.points[16] = 0.0
                    self.step.points[17] = 0.0
                self.bauschinger(
                    False,
                    direction,
                    direction_index - 1,
                    start_strain,
                    start_stress,
                    rejoin_strain,
                    rejoin_stress,
                    rejoin_tangent,
                )
        else:
            start_strain = (
                self.step.points[12] + direction * self.yield_stress / self.unloading_modulus
            )
            if (
                self.step.points[12] - self.previous_strain <= self.step.points[12] - start_strain
                and self.step.points[12] - self.natural_strain
                <= self.step.points[12] - start_strain
                and (self.step.points[12] >= self.natural_strain)
            ):
                self.natural_stress = self.step.points[13] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[12]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                if self.step.simple_reversal < 0.5:
                    self.step.points[15] = self.previous_strain
                    self.step.points[16] = self.previous_stress
                    self.step.points[17] = self.previous_tangent
                    self.step.simple_reversal = 1.0
                else:
                    self.step.points[12] = 0.0
                    self.step.points[13] = 0.0
                    self.step.points[14] = 0.0
                    self.step.simple_reversal = 0.0
                self.step.region = 8.0
                self.simple_tension_after_negative_minor()

    def simple_tension_after_positive_minor(mut self):
        var direction: Float64 = 1.0
        var direction_index: Int = 1
        var start_strain: Float64
        if self.natural_strain >= self.previous_strain:
            self.shifted_ultimate[direction_index - 1] = (
                direction * self.ultimate_strain + self.step.origins[direction_index - 1]
            )
            start_strain = (
                self.step.points[15] + direction * self.yield_stress / self.unloading_modulus
            )
            var start_stress: Float64 = self.step.points[16] + direction * self.yield_stress
            var rejoin_strain: Float64 = self.step.points[9]
            var rejoin_stress: Float64 = self.step.points[10]
            var rejoin_tangent: Float64 = self.step.points[11]
            if self.step.points[15] - self.natural_strain >= self.step.points[15] - start_strain:
                self.natural_stress = self.step.points[16] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[15]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                if self.step.simple_reversal > 0.5:
                    self.step.simple_reversal = 0.0
                    self.step.points[12] = 0.0
                    self.step.points[13] = 0.0
                    self.step.points[14] = 0.0
                self.bauschinger(
                    False,
                    direction,
                    direction_index - 1,
                    start_strain,
                    start_stress,
                    rejoin_strain,
                    rejoin_stress,
                    rejoin_tangent,
                )
        else:
            start_strain = (
                self.step.points[15] + direction * self.yield_stress / self.unloading_modulus
            )
            if (
                self.step.points[15] - self.previous_strain >= self.step.points[15] - start_strain
                and self.step.points[15] - self.natural_strain
                >= self.step.points[15] - start_strain
                and (self.step.points[15] <= self.natural_strain)
            ):
                self.natural_stress = self.step.points[16] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[15]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                if self.step.simple_reversal < 0.5:
                    self.step.points[12] = self.previous_strain
                    self.step.points[13] = self.previous_stress
                    self.step.points[14] = self.previous_tangent
                    self.step.simple_reversal = 1.0
                else:
                    self.step.points[15] = 0.0
                    self.step.points[16] = 0.0
                    self.step.points[17] = 0.0
                    self.step.simple_reversal = 0.0
                self.step.region = 5.0
                self.simple_compression_after_positive_minor()

    def simple_tension_after_negative_minor(mut self):
        var direction: Float64 = 1.0
        var direction_index: Int = 1
        var start_strain: Float64
        if self.natural_strain >= self.previous_strain:
            self.shifted_ultimate[direction_index - 1] = (
                direction * self.ultimate_strain + self.step.origins[direction_index - 1]
            )
            start_strain = (
                self.step.points[15] + direction * self.yield_stress / self.unloading_modulus
            )
            var start_stress: Float64 = self.step.points[16] + direction * self.yield_stress
            var rejoin_strain: Float64 = self.step.points[6]
            var rejoin_stress: Float64 = self.step.points[7]
            var rejoin_tangent: Float64 = self.step.points[8]
            if self.step.points[15] - self.natural_strain >= self.step.points[15] - start_strain:
                self.natural_stress = self.step.points[16] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[15]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                if self.step.simple_reversal > 0.5:
                    self.step.simple_reversal = 0.0
                    self.step.points[12] = 0.0
                    self.step.points[13] = 0.0
                    self.step.points[14] = 0.0
                self.bauschinger(
                    False,
                    direction,
                    direction_index - 1,
                    start_strain,
                    start_stress,
                    rejoin_strain,
                    rejoin_stress,
                    rejoin_tangent,
                )
        else:
            start_strain = (
                self.step.points[15] + direction * self.yield_stress / self.unloading_modulus
            )
            if (
                self.step.points[15] - self.previous_strain >= self.step.points[15] - start_strain
                and self.step.points[15] - self.natural_strain
                >= self.step.points[15] - start_strain
                and (self.step.points[15] <= self.natural_strain)
            ):
                self.natural_stress = self.step.points[16] + self.unloading_modulus * (
                    self.natural_strain - self.step.points[15]
                )
                self.natural_tangent = self.unloading_modulus
            else:
                if self.step.simple_reversal < 0.5:
                    self.step.points[12] = self.previous_strain
                    self.step.points[13] = self.previous_stress
                    self.step.points[14] = self.previous_tangent
                    self.step.simple_reversal = 1.0
                else:
                    self.step.points[15] = 0.0
                    self.step.points[16] = 0.0
                    self.step.points[17] = 0.0
                    self.step.simple_reversal = 0.0
                self.step.region = 6.0
                self.simple_compression_after_negative_minor()


struct DoddRestrHistory(ImplicitlyCopyable):
    var committed: DoddRestrStep
    var trial: DoddRestrStep
    var last_engineering_tangent: Float64

    def __init__(out self, modulus: Float64):
        self.committed = DoddRestrStep.initial(modulus)
        self.trial = self.committed
        self.last_engineering_tangent = 0.0


def dodd_restr_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref history = state.dodd_restr[0]
    # The wrapper reconstructs the new strain from the committed increment.
    var increment = strain - state.eps_c
    var calculation = DoddRestrTrial(
        definition,
        history.committed,
        state.eps_c + increment,
        history.last_engineering_tangent,
    )
    var next, stress, tangent = calculation.evaluate()
    history.trial = next
    history.last_engineering_tangent = tangent
    state.eps_t = strain
    state.sig_t = stress
    state.tangent_t = tangent
