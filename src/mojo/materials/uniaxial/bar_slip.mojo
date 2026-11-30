from std.math import pow


comptime PI = 3.14159265358979323846


def _bond_stress(unit: Int, weak: Bool) -> Tuple[Float64, Float64, Float64, Float64, Float64]:
    if unit == 1:
        return (0.05 if weak else 0.4, 1.8, 2.2, 3.7, 0.15)
    if unit == 2:
        if weak:
            return (0.6, 10.0, 13.0, 21.0, 0.6)
        return (4.8, 21.0, 26.0, 43.0, 1.8)
    if unit == 3:
        return (1.58 if weak else 12.65, 56.92, 69.57, 117.0, 4.74)
    if unit == 4:
        return (7.2 if weak else 57.6, 252.0, 312.0, 516.0, 21.6)
    if unit == 5:
        return (0.02 if weak else 0.15, 0.66, 0.82, 1.36, 0.06)
    return (0.24 if weak else 1.8, 7.92, 9.84, 16.32, 0.72)


def _slip_limit(unit: Int) -> Tuple[Float64, Float64, Float64]:
    if unit == 1:
        return (3.0, 10.0, 145.0)
    if unit == 2:
        return (3.0 / 25.43, 10.0 / 25.43, 1.0)
    if unit == 3:
        return (0.003, 0.01, 0.000145)
    if unit == 4:
        return (3.0 / (25.43 * 12.0), 10.0 / (25.43 * 12.0), 0.00694)
    if unit == 5:
        return (3.0 / 25.43, 10.0 / 25.43, 1000.0)
    return (3.0 / (25.43 * 12.0), 10.0 / (25.43 * 12.0), 6.94)


def _post_yield_slope(
    yield_stress: Float64,
    ultimate_stress: Float64,
    area: Float64,
    elastic_modulus: Float64,
    hardening_modulus: Float64,
    perimeter_area: Float64,
    plastic_bond: Float64,
    elastic_length: Float64,
    plastic_length: Float64,
    joint_length: Float64,
    weak: Bool,
) -> Float64:
    var numerator = (ultimate_stress - yield_stress) * area
    if elastic_length + plastic_length < joint_length and not weak:
        return numerator / (
            yield_stress * plastic_length / elastic_modulus
            + 0.5 * perimeter_area * plastic_bond * pow(plastic_length, 2.0) / hardening_modulus
        )
    var yielded_length = yield_stress / (plastic_bond * perimeter_area)
    return numerator / (
        perimeter_area
        * 0.5
        * plastic_bond
        * (
            pow(yielded_length, 2.0) / elastic_modulus
            - pow(elastic_length, 2.0) / elastic_modulus
            + pow(plastic_length, 2.0) / hardening_modulus
        )
        + yield_stress * plastic_length / elastic_modulus
    )


def bar_slip_backbone(
    input: List[Float64], weak: Bool, column: Bool, damage: Int, unit: Int
) -> List[Float64]:
    var concrete_strength = abs(input[0])
    var yield_stress = input[1]
    var elastic_modulus = input[2]
    var ultimate_stress = input[3]
    var hardening_modulus = input[4]
    var diameter = input[5]
    var joint_length = input[6]
    var bar_count = Float64(Int(input[7]))
    var width = input[8]
    var depth = input[9]
    var resolved_unit = unit
    if unit == 0:
        resolved_unit = 2 if concrete_strength >= 1000.0 else 1
    var bond = _bond_stress(resolved_unit, weak)
    var strength_root = pow(concrete_strength, 0.5)
    var plastic_bond_tension = bond[0] * strength_root
    var elastic_bond_tension = bond[1] * strength_root
    var elastic_bond_compression = bond[2] * strength_root
    var plastic_bond_compression = bond[3] * strength_root
    var residual_bond = bond[4] * strength_root
    var slip_limit = _slip_limit(resolved_unit)

    var area = PI * pow(diameter, 2.0) / 4.0
    var steel_area = area * bar_count
    var residual_tension = residual_bond * joint_length * PI * diameter * steel_area / area
    var perimeter_area = PI * diameter / area
    var elastic_tension_length = yield_stress / (elastic_bond_tension * perimeter_area)
    var plastic_tension_length = (ultimate_stress - yield_stress) / (
        plastic_bond_tension * perimeter_area
    )
    var elastic_compression_length = yield_stress / (elastic_bond_compression * perimeter_area)
    var plastic_compression_length = (ultimate_stress - yield_stress) / (
        plastic_bond_compression * perimeter_area
    )

    var tangent_tension = (
        2.0 * elastic_modulus * (elastic_bond_tension / yield_stress) * perimeter_area * steel_area
    )
    var tension_yield_force = yield_stress * steel_area
    var tension_yield_slip = tension_yield_force / tangent_tension
    var tension_post_yield = _post_yield_slope(
        yield_stress,
        ultimate_stress,
        steel_area,
        elastic_modulus,
        hardening_modulus,
        perimeter_area,
        plastic_bond_tension,
        elastic_tension_length,
        plastic_tension_length,
        joint_length,
        weak,
    )
    var tension_peak_slip = tension_yield_slip + (
        (ultimate_stress - yield_stress) * steel_area / tension_post_yield
    )
    var tension_peak_force = ultimate_stress * steel_area
    var tension_ultimate_slip = 10.0 * tension_peak_slip
    var tension_ultimate_force = tension_peak_force + (
        (tension_peak_force - tension_yield_force)
        * (tension_ultimate_slip - tension_peak_slip)
        / (tension_peak_slip - tension_yield_slip)
    )
    var strength_damage_limit = 1.0 - residual_tension / tension_peak_force

    var concrete_psi = slip_limit[2] * concrete_strength
    var beta1 = 0.85 - min(max((concrete_psi - 4000.0) * 0.05 / 1000.0, 0.0), 0.2)
    var lever_arm = 0.75 if column else 0.85
    var compression_factor = 1.0 + (
        0.85
        * concrete_strength
        * depth
        * width
        * 2.0
        * (1.0 - lever_arm)
        / (
            elastic_modulus
            * steel_area
            * 0.003
            * beta1
            * (1.0 - 0.1 * depth * beta1 / (2.0 * depth * (1.0 - lever_arm)))
        )
    )
    steel_area *= compression_factor
    var tangent_compression = (
        2.0
        * elastic_modulus
        * (elastic_bond_compression / yield_stress)
        * perimeter_area
        * steel_area
    )
    var compression_yield_force = -yield_stress * steel_area
    var compression_yield_slip = compression_yield_force / tangent_compression
    var compression_post_yield = _post_yield_slope(
        yield_stress,
        ultimate_stress,
        steel_area,
        elastic_modulus,
        hardening_modulus,
        perimeter_area,
        plastic_bond_compression,
        elastic_compression_length,
        plastic_compression_length,
        joint_length,
        weak,
    )
    var compression_peak_slip = -min(
        slip_limit[0],
        (
            yield_stress * steel_area / tangent_compression
            + (ultimate_stress - yield_stress) * steel_area / compression_post_yield
        ),
    )
    var compression_peak_force = -ultimate_stress * steel_area
    if compression_peak_slip == -slip_limit[0]:
        compression_peak_force = (
            compression_yield_force
            + (-slip_limit[0] + yield_stress * steel_area / tangent_compression)
            * compression_post_yield
        )
    var compression_ultimate_slip = -slip_limit[1]
    var compression_ultimate_force = compression_peak_force + (
        1.0e-3 * tangent_compression * (compression_ultimate_slip - compression_peak_slip)
    )
    steel_area /= compression_factor

    var unload_tension = (
        residual_bond
        * PI
        * diameter
        * steel_area
        * min(joint_length, elastic_compression_length + plastic_compression_length)
        / area
        / tension_peak_force
    )
    var unload_compression = (
        -residual_bond
        * PI
        * diameter
        * steel_area
        * min(joint_length, elastic_tension_length + plastic_tension_length)
        / area
        / compression_peak_force
    )
    var reload_compression = (
        1.1 * unload_compression * compression_ultimate_force / (0.5 * compression_yield_force)
    )
    var values: List[Float64] = [
        0.5 * tension_yield_force,
        0.5 * tension_yield_slip,
        tension_yield_force,
        tension_yield_slip,
        tension_peak_force,
        tension_peak_slip,
        tension_ultimate_force,
        tension_ultimate_slip,
        0.5 * compression_yield_force,
        0.5 * compression_yield_slip,
        compression_yield_force,
        compression_yield_slip,
        compression_peak_force,
        compression_peak_slip,
        compression_ultimate_force,
        compression_ultimate_slip,
        0.25,
        0.25,
        unload_tension,
        0.25,
        reload_compression,
        unload_compression,
        0.3,
        0.0,
        0.1,
        0.0,
        0.4,
        0.6,
        0.0,
        0.2,
        0.0,
        0.25,
        0.7,
        0.3,
        0.5,
        0.1,
        strength_damage_limit,
        10.0,
    ]
    if damage == 0:
        for i in range(22, 36):
            values[i] = 0.0
    elif damage == 1 and unit != 0:
        for i in range(32, 36):
            values[i] = 0.0
    elif damage == 2:
        values[32] = 11.8986
        values[33] = 0.0
        values[34] = 3.9694
        values[35] = 0.0
    return values^
