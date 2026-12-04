from std.math import pow

from materials.uniaxial.core import UniMaterialDef, UniMaterialDefinition, UniMaterialPointState
from tag_types import UniMaterialTypeTag


def hysteretic_poly_definition(
    ka: Float64, kb: Float64, exponent: Float64, cubic: Float64, quintic: Float64, tol: Float64
) raises -> UniMaterialDef:
    if ka <= 0.0 or kb >= ka or exponent <= 0.0 or exponent == 1.0:
        raise Error("HystereticPoly requires ka > 0, kb < ka and a > 0 with a != 1")
    var stiffness = ka - kb
    var uo = 0.5 * (pow(stiffness / tol, 1.0 / exponent) - 1.0)
    var displacement = 1.0 + 2.0 * uo
    var inverse_exponent = 1.0 / (1.0 - exponent)
    var displacement_power = pow(displacement, 1.0 - exponent)
    var force = 0.5 * stiffness * (displacement_power - 1.0) / (1.0 - exponent)
    var shift = displacement - pow(
        (1.0 - exponent) / stiffness * (stiffness * inverse_exponent * displacement_power - force),
        inverse_exponent,
    )
    var initial = kb + stiffness * pow(1.0 - shift + 2.0 * uo, -exponent)
    return UniMaterialDef(
        UniMaterialTypeTag.HystereticPoly,
        ka,
        kb,
        exponent,
        cubic,
        quintic,
        uo,
        force,
        stiffness,
        displacement_power,
        initial,
        tol,
    )


def hysteretic_poly_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var origin = state.eps_c
    var direction = -1.0 if strain - origin < 0.0 else 1.0
    var kb = definition.p1
    var exponent = definition.p2
    var cubic = definition.p3
    var quintic = definition.p4
    var uo = definition.p5
    var force = definition.p6
    var stiffness = definition.p7
    var displacement_power = definition.p8
    var inverse_exponent = 1.0 / (1.0 - exponent)
    var center = (
        origin
        + direction * (1.0 + 2.0 * uo)
        - direction
        * pow(
            direction
            * (1.0 - exponent)
            / stiffness
            * (
                state.sig_c
                - cubic * pow(origin, 3.0)
                - quintic * pow(origin, 5.0)
                - kb * origin
                - direction * force
                + stiffness * inverse_exponent * displacement_power / direction
            ),
            inverse_exponent,
        )
    )
    var distance = 1.0 + direction * strain - direction * center + 2.0 * uo
    state.eps_t = strain
    state.sig_t = (
        cubic * pow(strain, 3.0)
        + quintic * pow(strain, 5.0)
        + kb * strain
        + stiffness
        * (
            pow(distance, 1.0 - exponent) / direction / (1.0 - exponent)
            - inverse_exponent * displacement_power / direction
        )
        + direction * force
    )
    state.tangent_t = (
        3.0 * cubic * pow(strain, 2.0)
        + 5.0 * quintic * pow(strain, 4.0)
        + kb
        + stiffness * pow(distance, -exponent)
    )
