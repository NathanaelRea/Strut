from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct UniaxialJ2History(ImplicitlyCopyable, Movable):
    var plastic_strain: Float64
    var backstress: Float64
    var accumulated_plastic_strain: Float64


def uniaxial_j2_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var modulus = definition.p0
    var strength = definition.p1
    var kinematic = definition.p2
    var isotropic = definition.p3
    state.eps_t = strain
    ref committed = state.uniaxial_j2[0]
    ref trial = state.uniaxial_j2[1]
    trial = committed

    # The released factory starts with all four coefficients zero.
    if modulus == 0.0 and strength == 0.0 and kinematic == 0.0 and isotropic == 0.0:
        state.sig_t = 0.0
        state.tangent_t = 0.0
        return

    var elastic_stress = modulus * (strain - committed.plastic_strain)
    var relative_stress = elastic_stress - committed.backstress
    var excess = abs(relative_stress) - (
        strength + isotropic * committed.accumulated_plastic_strain
    )
    if excess <= -2.220446049250313e-16 * modulus:
        state.sig_t = elastic_stress
        state.tangent_t = modulus
        return

    var increment = excess / (modulus + kinematic + isotropic)
    var direction = -1.0 if relative_stress < 0.0 else 1.0
    trial.plastic_strain = committed.plastic_strain + increment * direction
    trial.backstress = committed.backstress + kinematic * increment * direction
    trial.accumulated_plastic_strain = committed.accumulated_plastic_strain + increment
    state.sig_t = modulus * (strain - trial.plastic_strain)
    state.tangent_t = modulus * (kinematic + isotropic) / (modulus + kinematic + isotropic)
