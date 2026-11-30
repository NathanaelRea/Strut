from std.math import log, pow, sqrt
from std.memory import ArcPointer


comptime PI = 3.14159265358979323846


struct ConfinedTransverseSteel(ImplicitlyCopyable, Movable):
    var half_length: Float64
    var diameter: Float64
    var spacing: Float64
    var yield_stress: Float64
    var modulus: Float64
    var hardening: Float64
    var ductility: Float64
    var area: Float64
    var inertia: Float64

    def __init__(
        out self,
        half_length: Float64,
        diameter: Float64,
        spacing: Float64,
        yield_stress: Float64,
        modulus: Float64,
        hardening: Float64,
        ductility: Float64,
    ):
        self.half_length = half_length
        self.diameter = diameter
        self.spacing = spacing
        self.yield_stress = yield_stress
        self.modulus = modulus
        self.hardening = hardening
        self.ductility = ductility
        self.area = PI * pow(diameter, 2.0) / 4.0
        self.inertia = PI * pow(diameter, 4.0) / 64.0

    def efficiency(self, longitudinal_diameter: Float64) -> Float64:
        var near_end = min(pow(1.0 - self.spacing / (4.0 * self.half_length), 2.0), 1.0)
        var ratio = pow(longitudinal_diameter / self.spacing, 3.0)
        var slenderness = self.diameter / self.half_length
        var diameter_ratio = self.diameter / longitudinal_diameter
        var along_column = 45.0 * ratio / (45.0 * ratio + diameter_ratio * slenderness)
        if self.diameter == 0.0:
            return 1.0
        return max(along_column, near_end)

    def secant(self, circular: Bool, a: Float64, b: Float64, previous: Float64) -> Float64:
        var yield_strain = self.yield_stress / self.modulus
        var strain: Float64
        if circular:
            strain = b * self.half_length / (previous * self.area)
        else:
            strain = (
                self.spacing
                * pow(self.half_length, 3.0)
                * (a + 3.0 * b)
                / (3.0 * previous * self.area)
            )
        if strain > self.ductility * yield_strain:
            return previous
        if strain >= yield_strain:
            return (
                self.yield_stress + self.hardening * self.modulus * (strain - yield_strain)
            ) / strain
        return previous

    def airy_constants(
        self,
        circular: Bool,
        concrete_modulus: Float64,
        poisson: Float64,
        steel_modulus: Float64,
        strain: Float64,
    ) -> Tuple[Float64, Float64]:
        var half_length = self.half_length
        var spacing = self.spacing
        if circular:
            var numerator = concrete_modulus * steel_modulus * self.area * poisson * spacing
            var denominator = half_length * concrete_modulus * spacing + (
                steel_modulus * self.area * (1.0 - poisson) * (poisson * strain + 1.0)
            )
            return (0.0, numerator / denominator * strain)

        var concrete_square = pow(concrete_modulus, 2.0)
        var length_square = pow(half_length, 2.0)
        var a_numerator = (
            21.0 * spacing * concrete_square * steel_modulus * self.area * poisson * half_length
        )
        var denominator_1 = 25.0 * pow(spacing, 2.0) * concrete_square * pow(half_length, 4.0)
        var denominator_2 = (
            6.0
            * spacing
            * concrete_modulus
            * steel_modulus
            * half_length
            * (
                315.0 * self.inertia * (poisson + 1.0)
                + 2.0 * length_square * self.area * (2.0 * poisson + 5.0)
            )
        )
        var denominator_3 = (
            -1890.0 * concrete_square * self.inertia * self.area * (pow(poisson, 2.0) - 1.0)
        )
        var a_denominator = denominator_1 + denominator_2 + denominator_3
        var b_numerator = (
            18.0
            * concrete_modulus
            * steel_modulus
            * self.area
            * poisson
            * (
                spacing * concrete_modulus * pow(half_length, 3.0)
                + 105.0 * steel_modulus * self.inertia * (poisson + 1.0)
            )
        )
        var b_denominator = length_square * a_denominator
        return (a_numerator / a_denominator * strain, b_numerator / b_denominator * strain)


@fieldwise_init
struct ConfinedConcreteParameters(ImplicitlyCopyable, Movable):
    var section: Int
    var strength: Float64
    var strength_ratio: Float64
    var modulus: Float64
    var ultimate_mode: Int
    var ultimate: Float64
    var ultimate_limit: Float64
    var poisson_mode: Int
    var poisson: Float64
    var longitudinal_diameter: Float64
    var gravel: Bool
    var silica: Bool
    var tolerance: Float64
    var max_iterations: Int

    def scott_limit(self, steel: List[ConfinedTransverseSteel]) -> Float64:
        var area = steel[0].area
        var length = steel[0].half_length
        var spacing = steel[0].spacing
        var ratio: Float64
        if self.section == 1 or self.section == 6:
            ratio = 2.0 * area / (spacing * length)
        elif self.section == 2:
            ratio = (2.0 * area + steel[1].area) / (spacing * length)
        elif self.section == 3:
            ratio = (2.0 * area + sqrt(2.0) * steel[1].area) / (spacing * length)
        elif self.section == 41:
            ratio = (3.0 * area + steel[1].area) / (spacing * length)
        elif self.section == 42:
            ratio = 2.0 * (area + steel[1].area) / (spacing * length)
        elif self.section == 5:
            ratio = 2.0 * (area + (1.0 + sqrt(2.0)) / 3.0 * steel[1].area) / (spacing * length)
        else:
            ratio = (
                area * (length + steel[1].half_length) / (spacing * length * steel[1].half_length)
            )
        return 0.004 + 0.9 * ratio * (steel[0].yield_stress / 300.0)


struct AttardSetungeConcrete(ImplicitlyCopyable, Movable):
    var peak: Float64
    var peak_strain: Float64
    var inflection: Float64
    var inflection_strain: Float64
    var tensile: Float64
    var proportional_limit: Float64
    var initial_factor: Float64
    var tangent: Float64

    def __init__(out self, params: ConfinedConcreteParameters):
        var strength = params.strength
        self.peak = strength * params.strength_ratio
        self.proportional_limit = 0.45 * self.peak
        self.initial_factor = 1.17 - 0.17 * (strength - 20.0) / (100.0 - 20.0)
        if strength >= 100.0:
            self.initial_factor = 1.0
        elif strength <= 20.0:
            self.initial_factor = 1.17
        self.tangent = self.initial_factor * params.modulus
        var aggregate = 3.78 if params.gravel else 4.26
        self.peak_strain = (strength / params.modulus) * aggregate / pow(strength, 0.25)
        self.inflection_strain = (2.5 - 0.3 * log(self.peak)) * self.peak_strain
        self.inflection = (1.41 - 0.17 * log(self.peak)) * self.peak
        self.tensile = 0.9 * (
            0.62 * pow(self.peak, 0.5) if params.silica else 0.32 * pow(self.peak, 0.67)
        )

    def evaluate(
        self,
        strain: Float64,
        pressure: Float64,
        residual: Float64,
        mut ultimate: Float64,
        mode: Int,
        ultimate_limit: Float64,
    ) -> Float64:
        var peak = self.peak
        var at_peak = self.peak_strain
        var descending_a: Float64
        var descending_b: Float64
        if pressure == 0.0:
            descending_a = (
                self.inflection
                / (at_peak * self.inflection_strain)
                * (pow(self.inflection_strain - at_peak, 2.0) / (peak - self.inflection))
            )
            descending_b = 0.0
        else:
            var ratio = pressure / peak
            var confinement = 1.25 * (1.0 + 0.062 * pressure / peak) * pow(peak, -0.21)
            peak = pow(pressure / self.tensile + 1.0, confinement) * self.peak
            at_peak = (1.0 + (17.0 - 0.06 * self.peak) * pressure / self.peak) * self.peak_strain
            var inflection = (
                (self.inflection / self.peak - 1.0) / (5.06 * pow(ratio, 0.57) + 1.0) + 1.0
            ) * peak
            var at_inflection = (
                (self.inflection_strain / self.peak_strain - 2.0) / (1.12 * pow(ratio, 0.26) + 1.0)
                + 2.0
            ) * at_peak
            var confinement_second = (1.45 - 0.25 * log(self.peak)) * self.peak
            var second = (
                (confinement_second / self.peak - 1.0) / (6.35 * pow(ratio, 0.62) + 1.0) + 1.0
            ) * peak
            var at_second = 2.0 * at_inflection - at_peak
            var first_secant = inflection / at_inflection
            var second_secant = second / at_second
            descending_a = (
                (at_second - at_inflection)
                / at_peak
                * (
                    at_second * first_secant / (peak - inflection)
                    - 4.0 * at_inflection * second_secant / (peak - second)
                )
            )
            descending_b = (at_inflection - at_second) * (
                first_secant / (peak - inflection) - 4.0 * second_secant / (peak - second)
            )

        var strain_ratio = strain / at_peak
        var a = descending_a
        var b = descending_b
        if strain <= at_peak:
            a = self.tangent * at_peak / peak
            var b1 = pow(a - 1.0, 2.0) / (
                self.initial_factor * (1.0 - self.proportional_limit / peak)
            )
            var b2 = (
                pow(a, 2.0)
                * (1.0 - self.initial_factor)
                / (
                    pow(self.initial_factor, 2.0)
                    * self.proportional_limit
                    / peak
                    * (1.0 - self.proportional_limit / peak)
                )
            )
            b = b1 + b2 - 1.0
            if pressure != 0.0 and b <= -1.0:
                b = -1.0
        var stress_ratio = (a * strain_ratio + b * pow(strain_ratio, 2.0)) / (
            1.0 + (a - 2.0) * strain_ratio + (b + 1.0) * pow(strain_ratio, 2.0)
        )

        if mode == 2:
            var y = residual / peak
            var linear = descending_a * (1.0 - y) + 2.0 * y
            var quadratic = descending_b * (1.0 - y) - y
            var discriminant = pow(linear, 2.0) + 4.0 * quadratic * y
            var x = (-linear - pow(discriminant, 0.5)) / (2.0 * quadratic)
            ultimate = ultimate_limit if x <= 0.0 else x * at_peak
        return stress_ratio * peak


def _combine_pressure(
    section: Int, steel: List[ConfinedTransverseSteel], pressure: List[Float64]
) -> Float64:
    var dim = len(steel)
    var a = steel[0].half_length
    if section == 1 or section == 6:
        if dim == 1:
            return pressure[0]
        return pow(a / steel[1].half_length, 2.0) * pressure[0] + pressure[1]
    if section == 2 or section == 3:
        if dim == 2:
            return pressure[0] + pressure[1] / 2.0
        return (pressure[0] + 0.5 * pressure[1]) * pow(a / steel[2].half_length, 2.0) + pressure[2]
    var b = steel[1].half_length
    if section == 41:
        var c = steel[2].half_length
        var d = steel[3].half_length
        var first = (pressure[1] * pow(b, 2.0) + pressure[0] * (a - b) * b) / (a * b)
        var second = (pressure[3] * pow(d, 2.0) + pressure[2] * (c - d) * d) / (c * d)
        if dim == 4:
            return (1.0 + d / a) * first + d / a * second
        var wrapping = pow(steel[4].half_length, 2.0)
        return first * a * (a + d) / wrapping + second * d * a / wrapping + pressure[4]
    if section == 42:
        var c = steel[2].half_length
        var second = (pressure[2] * pow(c, 2.0) + pressure[1] * (b - c) * c) / (b * c)
        if dim == 3:
            return pressure[0] + (2.0 * c / a) * second
        var wrapping = steel[3].half_length
        return (
            pressure[0] * pow(a / wrapping, 2.0)
            + 2.0 * (c * a / pow(wrapping, 2.0)) * second
            + pressure[3]
        )
    if section == 5:
        if dim == 2:
            return pressure[1] * PI / 4.0 + pressure[0]
        var ratio = pow(a / steel[2].half_length, 2.0)
        return pressure[0] * ratio + pressure[1] * (PI / 4.0) * ratio + pressure[2]
    var first = (pressure[1] * pow(b, 2.0) + pressure[0] * (a - b) * b) / (a * b)
    if dim == 2:
        return first
    var c = steel[2].half_length
    var d = steel[3].half_length
    var second = (pressure[3] * pow(d, 2.0) + pressure[2] * (c - d) * d) / (c * d)
    return (a * b) / (c * d) * first + second


def confined_concrete_envelope(
    params: ConfinedConcreteParameters, reinforcement: List[ConfinedTransverseSteel]
) -> Tuple[ArcPointer[List[Float64]], Float64, Float64, Float64]:
    var concrete = AttardSetungeConcrete(params)
    var dim = len(reinforcement)
    var efficiency = List[Float64](capacity=dim)
    var steel_modulus = List[Float64](capacity=dim)
    var airy = List[Tuple[Float64, Float64]](capacity=dim)
    var pressure = List[Float64](capacity=dim)
    for j in range(dim):
        efficiency.append(reinforcement[j].efficiency(params.longitudinal_diameter))
        steel_modulus.append(reinforcement[j].modulus)
        airy.append((0.0, 0.0))
        pressure.append(0.0)

    var points = List[Float64]()
    var strain = 0.0
    var ultimate = params.ultimate
    if params.ultimate_mode == 1:
        ultimate = params.scott_limit(reinforcement)
    elif params.ultimate_mode == 2:
        ultimate = params.ultimate_limit
    var modulus = concrete.tangent
    var peak_strain = 0.0
    var peak_stress = 0.0
    var residual = 0.0
    comptime increment = 0.0005
    while True:
        var poisson = params.poisson
        if params.poisson_mode != 0:
            var ratio = strain / concrete.peak_strain
            poisson = 0.2 * (1.0 + 0.2 * ratio - pow(ratio, 2.0) + 1.55 * pow(ratio, 3.0))
            if params.poisson_mode == 1 and poisson >= 0.5:
                poisson = 0.5
        for j in range(dim):
            airy[j] = (0.0, 0.0)
        var difference = 0.0
        var oscillating = False
        var stress = 0.0
        for iteration in range(max(params.max_iterations, 1)):
            for j in range(dim):
                ref steel = reinforcement[j]
                var circular = params.section == 6 or (params.section == 5 and j == 1)
                steel_modulus[j] = steel.secant(circular, airy[j][0], airy[j][1], steel_modulus[j])
                airy[j] = steel.airy_constants(circular, modulus, poisson, steel_modulus[j], strain)
                pressure[j] = efficiency[j] * (
                    airy[j][1]
                    / steel.spacing if circular else airy[j][1]
                    * pow(steel.half_length, 2.0)
                )
            var confinement = _combine_pressure(params.section, reinforcement, pressure)
            stress = concrete.evaluate(
                strain, confinement, residual, ultimate, params.ultimate_mode, params.ultimate_limit
            )
            var new_modulus = concrete.tangent if stress == 0.0 else stress / strain
            var previous_difference = difference
            difference = new_modulus - modulus
            var relative_difference = difference / modulus
            if iteration > 0 and (
                (previous_difference < 0.0 and difference > 0.0)
                or (previous_difference > 0.0 and difference < 0.0)
            ):
                oscillating = True
            modulus = (modulus + new_modulus) / 2.0 if oscillating else new_modulus
            if not (abs(relative_difference) > params.tolerance):
                break
        if stress > peak_stress:
            peak_stress = stress
            peak_strain = -strain
            if params.ultimate_mode == 2:
                residual = params.ultimate * peak_stress
        points.append(-strain)
        points.append(-stress if stress == stress else 0.0)
        var next = strain + increment
        if not (next <= ultimate + increment / 10.0) or (
            params.ultimate_mode == 2 and not (next <= params.ultimate_limit + increment / 10.0)
        ):
            break
        strain = ultimate if next > ultimate else next
    return (ArcPointer(points^), concrete.tangent, peak_strain, -ultimate)
