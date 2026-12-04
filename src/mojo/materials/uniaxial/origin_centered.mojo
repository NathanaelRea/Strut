from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


struct OriginCenteredExtremes(ImplicitlyCopyable, Movable):
    var minimum_strain: Float64
    var minimum_stress: Float64
    var maximum_strain: Float64
    var maximum_stress: Float64

    def __init__(out self):
        self.minimum_strain = 0.0
        self.minimum_stress = 0.0
        self.maximum_strain = 0.0
        self.maximum_stress = 0.0


def origin_centered_response(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref committed = state.origin_centered[0]
    ref trial = state.origin_centered[1]
    var tangent = state.tangent_c
    var stress = state.sig_c
    var increment = strain - state.eps_c
    if increment != 0.0:
        var direction = 1.0 if increment > 0.0 else -1.0
        var oriented_strain = direction * strain
        var extreme_strain = (
            committed.maximum_strain if increment > 0.0 else committed.minimum_strain
        )
        var extreme_stress = (
            committed.maximum_stress if increment > 0.0 else committed.minimum_stress
        )
        if oriented_strain < 0.0:
            tangent = state.sig_c / state.eps_c
            stress = tangent * strain
        elif oriented_strain < direction * extreme_strain:
            tangent = extreme_stress / extreme_strain
            stress = tangent * strain
        elif oriented_strain < definition.p1:
            tangent = definition.p0
            stress = tangent * strain
        elif oriented_strain < definition.p3:
            tangent = definition.p7
            stress = direction * (tangent * (oriented_strain - definition.p1) + definition.p2)
        elif oriented_strain < definition.p5:
            tangent = definition.p8
            stress = direction * (tangent * (oriented_strain - definition.p3) + definition.p4)
        else:
            tangent = 0.0
            stress = direction * definition.p6
    if strain > trial.maximum_strain:
        trial.maximum_strain = strain
        trial.maximum_stress = stress
    elif strain < trial.minimum_strain:
        trial.minimum_strain = strain
        trial.minimum_stress = stress
    state.eps_t = strain
    state.sig_t = stress
    state.tangent_t = tangent
