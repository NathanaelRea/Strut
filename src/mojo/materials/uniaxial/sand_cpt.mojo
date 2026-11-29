from std.collections import List
from std.math import abs, sqrt, tan, tanh

from materials.uniaxial.multilinear import StressStrainPoint


comptime _PI: Float64 = 3.141592653589793
comptime SAND_CPT_STRAIN_TOLERANCE: Float64 = 2.220446049250313e-16


def _effective_area_ratio(diameter: Float64, thickness: Float64, cone_diameter: Float64) -> Float64:
    var inside = diameter - 2.0 * thickness
    var plug = tanh(0.3 * sqrt(inside / cone_diameter))
    return 1.0 - plug * (inside / diameter) ** 2.0


def qb_sand_cpt_points(
    tip_resistance: Float64, diameter: Float64, thickness: Float64, cone_diameter: Float64
) -> List[StressStrainPoint]:
    var area_ratio = 1.0
    if thickness >= SAND_CPT_STRAIN_TOLERANCE:
        area_ratio = _effective_area_ratio(diameter, thickness, cone_diameter)
    var capacity = (0.12 + 0.38 * area_ratio) * tip_resistance
    var area = _PI * diameter**2.0 / 4.0
    var points = List[StressStrainPoint](capacity=10)
    for i in range(10):
        var fraction = 0.1 + Float64(i) * 0.1
        var normalized_displacement = 0.01 * fraction / (1.0 - 0.9 * fraction)
        points.append(
            StressStrainPoint(normalized_displacement * diameter, fraction * capacity * area)
        )
    return points^


def sand_cpt_response(
    points: List[StressStrainPoint], strain: Float64, start: Int, count: Int
) -> Tuple[Float64, Float64]:
    ref first = points[start]
    if abs(strain) <= abs(first.strain):
        var initial_tangent = first.stress / first.strain
        return strain * initial_tangent, initial_tangent
    var end = start + count - 1
    ref last = points[end]
    if abs(strain) >= abs(last.strain):
        return last.stress, 0.0
    var index = start + 1
    while index < end and abs(strain) > abs(points[index].strain):
        index += 1
    ref lower = points[index - 1]
    ref upper = points[index]
    var tangent = (upper.stress - lower.stress) / (upper.strain - lower.strain)
    return upper.stress + (strain - upper.strain) * tangent, tangent


def tz_sand_cpt_points(
    tip_resistance: Float64,
    vertical_stress: Float64,
    diameter: Float64,
    thickness: Float64,
    height: Float64,
    segment_length: Float64,
    cone_diameter: Float64,
    atmospheric_pressure: Float64,
    friction_angle: Float64,
) -> List[StressStrainPoint]:
    var qc = 1.0e-9 if tip_resistance < SAND_CPT_STRAIN_TOLERANCE else tip_resistance
    var sigma = 1.0e-9 if vertical_stress < SAND_CPT_STRAIN_TOLERANCE else vertical_stress
    var area_ratio = _effective_area_ratio(diameter, thickness, cone_diameter)
    var distance = max(1.0, height / diameter)
    var stationary = qc / 44.0 * area_ratio**0.3 * distance**-0.4
    var increase = qc / 10.0 * (qc / sigma) ** -0.33 * (cone_diameter / diameter)
    var shaft_capacity = (stationary + increase) * tan(friction_angle * _PI / 180.0)
    var peak_displacement = sqrt(qc) * sigma**0.25 * diameter / atmospheric_pressure**0.75
    var points = List[StressStrainPoint](capacity=20)
    for i in range(10):
        var fraction = 0.125 + Float64(i) * 0.1
        var normalized_force = 2.0 * fraction * (1.0 - 0.5 * fraction)
        points.append(
            StressStrainPoint(
                fraction * peak_displacement / 1250.0,
                normalized_force * shaft_capacity * _PI * diameter * segment_length,
            )
        )
    for i in range(10):
        var fraction = 0.125 + Float64(i) * 0.1
        var normalized_force = 2.0 * fraction * (1.0 - 0.5 * fraction)
        points.append(
            StressStrainPoint(
                -fraction * peak_displacement / 625.0,
                -0.75 * normalized_force * shaft_capacity * _PI * diameter * segment_length,
            )
        )
    return points^
