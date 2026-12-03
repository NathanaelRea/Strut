from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from std.math import abs, pow


struct Steel03History(ImplicitlyCopyable):
    var minimum_strain: Float64
    var maximum_strain: Float64
    var tension_shift: Float64
    var compression_shift: Float64
    var direction: Int
    var intersection_strain: Float64
    var intersection_stress: Float64
    var reversal_strain: Float64
    var reversal_stress: Float64
    var curvature: Float64

    def __init__(out self, material: UniMaterialDefinition):
        self.minimum_strain = 0.0
        self.maximum_strain = 0.0
        self.tension_shift = 1.0
        self.compression_shift = 1.0
        self.direction = 0
        self.intersection_strain = 0.0
        self.intersection_stress = 0.0
        self.reversal_strain = 0.0
        self.reversal_stress = 0.0
        self.curvature = _steel03_curvature(material, 0.0)


def _steel03_curvature(material: UniMaterialDefinition, normalized_strain: Float64) -> Float64:
    var curvature = material.p3
    var cR1 = material.p4
    var cR2 = material.p5
    var distance = abs(normalized_strain)
    if cR1 < 0.1 and cR2 < 0.1:
        var base = curvature * 2.0 / 20.0
        # OpenSees evaluates 15/7 with integer division.
        var first = -distance / 7.0 + 2.0 * base
        var second = -4.0 * distance + 6.0 * base
        return max(base, max(first, second))
    var result = curvature * (1.0 - cR1 * distance / (cR2 + distance))
    return 1.0e-8 if result < 0.0 else result


def steel03_set_trial(
    material: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    state.steel03[1] = state.steel03[0]
    ref history = state.steel03[1]
    var delta = strain - state.eps_c
    if abs(delta) <= 2.220446049250313e-16:
        return
    state.eps_t = strain
    var fy = material.p0
    var elastic = material.p1
    var hardening = material.p2
    var yield_strain = fy / elastic
    var hardening_stiffness = hardening * elastic
    var hardening_stress = hardening_stiffness * strain

    if history.direction == 0:
        history.maximum_strain = yield_strain
        history.minimum_strain = -yield_strain
        history.direction = 1 if delta > 0.0 else -1
        history.intersection_strain = Float64(history.direction) * yield_strain
        history.intersection_stress = Float64(history.direction) * fy
        var transition = 1.0 + pow(abs(strain / yield_strain), history.curvature)
        state.sig_t = hardening_stress + (1.0 - hardening) * elastic * strain / pow(
            transition, 1.0 / history.curvature
        )
        state.tangent_t = hardening_stiffness + elastic * (1.0 - hardening) / pow(
            transition, 1.0 + 1.0 / history.curvature
        )
        return

    var elastic_stress = state.sig_c + elastic * delta
    if history.direction == 1 and delta < 0.0:
        var compression_yield = history.compression_shift * (fy * (1.0 - hardening))
        history.direction = -1
        history.maximum_strain = max(history.maximum_strain, state.eps_c)
        history.compression_shift = 1.0 + material.p6 * pow(
            (history.maximum_strain - history.minimum_strain) / (2.0 * material.p7 * yield_strain),
            0.8,
        )
        history.reversal_strain = state.eps_c
        history.reversal_stress = state.sig_c
        history.intersection_strain = (compression_yield + elastic_stress) / elastic / (
            hardening - 1.0
        ) + strain / (1.0 - hardening)
        history.intersection_stress = (
            1.0
            / (hardening - 1.0)
            * (hardening * compression_yield + hardening * elastic_stress - hardening_stress)
            - compression_yield
        )
        history.curvature = _steel03_curvature(
            material, (history.intersection_strain - history.minimum_strain) / yield_strain
        )
    elif history.direction == -1 and delta > 0.0:
        var tension_yield = history.tension_shift * (fy * (1.0 - hardening))
        history.direction = 1
        history.minimum_strain = min(history.minimum_strain, state.eps_c)
        history.tension_shift = 1.0 + material.p8 * pow(
            (history.maximum_strain - history.minimum_strain) / (2.0 * material.p9 * yield_strain),
            0.8,
        )
        history.reversal_strain = state.eps_c
        history.reversal_stress = state.sig_c
        history.intersection_strain = (tension_yield - elastic_stress) / elastic / (
            1.0 - hardening
        ) + strain / (1.0 - hardening)
        history.intersection_stress = (
            1.0
            / (1.0 - hardening)
            * (hardening * tension_yield - hardening * elastic_stress + hardening_stress)
            + tension_yield
        )
        history.curvature = _steel03_curvature(
            material, (history.maximum_strain - history.intersection_strain) / yield_strain
        )

    var branch_strain = history.intersection_strain - history.reversal_strain
    var branch_stress = history.intersection_stress - history.reversal_stress
    var current_strain = strain - history.reversal_strain
    var slope = branch_stress / branch_strain
    var transition = 1.0 + pow(abs(current_strain / branch_strain), history.curvature)
    state.sig_t = (
        history.reversal_stress
        + hardening * slope * current_strain
        + ((1.0 - hardening) * slope * current_strain / pow(transition, 1.0 / history.curvature))
    )
    state.tangent_t = slope * hardening + slope * (1.0 - hardening) / pow(
        transition, 1.0 + 1.0 / history.curvature
    )
