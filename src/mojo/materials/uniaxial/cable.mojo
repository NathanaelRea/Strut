def cable_response(
    prestress: Float64, modulus: Float64, unit_weight: Float64, length: Float64, strain: Float64
) -> Tuple[Float64, Float64]:
    var upper = prestress if strain < 0.0 else modulus * strain + prestress
    var lower = 0.0
    var middle = 0.0
    var iterations = 0
    var weight_squared_length_squared = unit_weight * unit_weight * length * length
    while abs(upper - lower) / upper > 1.0e-8 and iterations < 100:
        middle = 0.5 * (upper + lower)
        var middle_strain = -10.0
        if middle > 0.0:
            var elastic = (
                1.0
                / modulus
                * (middle - prestress)
                * (1.0 + weight_squared_length_squared / (24.0 * middle))
            )
            # The source computes 1 / 24 with integer division.
            var geometric = (
                0.0
                * unit_weight
                * unit_weight
                * length
                * length
                * (1.0 / (prestress * prestress) - 1.0 / (middle * middle))
            )
            middle_strain = elastic + geometric
        if middle_strain <= strain:
            lower = middle
        else:
            upper = middle
        iterations += 1
    var stress = 0.0 if iterations == 100 else middle
    var elastic_flexibility = (
        1.0
        / modulus
        * (
            1.0
            - weight_squared_length_squared
            / (24.0 * stress * stress)
            * (1.0 - 2.0 * prestress / stress)
        )
    )
    var geometric_flexibility = (
        1.0 / 12.0 * weight_squared_length_squared / (stress * stress * stress)
    )
    var flexibility = elastic_flexibility + geometric_flexibility
    return (stress, 1.0 / flexibility if flexibility != 0.0 else 1.0e-8)
