from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct SelfCenteringBranch(ImplicitlyCopyable, Movable):
    var inner_strain: Float64
    var inner_stress: Float64
    var outer_strain: Float64
    var outer_stress: Float64
    var activation_strain: Float64


@fieldwise_init
struct SelfCenteringHistory(ImplicitlyCopyable, Movable):
    # Both branches store strain and stress magnitudes in their loading directions.
    var positive: SelfCenteringBranch
    var negative: SelfCenteringBranch
    var slip: Float64

    def __init__(out self, stiffness: Float64, force: Float64, beta: Float64):
        var strain = force / stiffness
        var branch = SelfCenteringBranch(
            (1.0 - beta) * strain,
            (1.0 - beta) * force,
            strain,
            force,
            0.0,
        )
        self = Self(branch, branch, 0.0)


def self_centering_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var increment = strain - state.eps_c
    if abs(increment) < 2.220446049250313e-16:
        return
    state.eps_t = strain
    ref committed = state.self_centering[0]
    ref trial = state.self_centering[1]
    var spring_strain = strain - committed.slip
    var stiffness = definition.p0
    var post_activation = definition.p1
    var force = definition.p2
    var beta = definition.p3
    var slip = definition.p4
    var bearing = definition.p5
    var activation = force / stiffness
    if abs(spring_strain) <= (1.0 - beta) * force / stiffness:
        state.sig_t = stiffness * spring_strain
        state.tangent_t = stiffness
        return

    var direction = 1.0 if spring_strain >= 0.0 else -1.0
    var magnitude = direction * spring_strain
    if bearing != 0.0 and direction * strain > bearing:
        var bearing_strain = slip if slip != 0.0 and slip < bearing else bearing
        var bearing_force = force + (bearing_strain - activation) * post_activation
        state.sig_t = direction * bearing_force + (strain - direction * bearing) * (
            definition.p6 * stiffness
        )
        state.tangent_t = definition.p6 * stiffness
        return
    if slip != 0.0 and magnitude > slip:
        state.sig_t = direction * (force + (slip - activation) * post_activation)
        trial.slip = committed.slip + increment
        # The OpenSees slip branch leaves the previous trial tangent in place.
        return

    var history = committed.positive if direction > 0.0 else committed.negative
    if history.inner_strain <= magnitude <= history.outer_strain:
        state.sig_t = direction * (magnitude - history.activation_strain) * stiffness
        state.tangent_t = stiffness
        return

    var stress: Float64
    if magnitude > history.outer_strain:
        stress = history.outer_stress + (magnitude - history.outer_strain) * post_activation
        history.outer_strain = magnitude
        history.outer_stress = stress
        history.inner_strain = magnitude - beta * force / stiffness
        history.inner_stress = stress - beta * force
    else:
        stress = history.inner_stress + (magnitude - history.inner_strain) * post_activation
        history.inner_strain = magnitude
        history.inner_stress = stress
        history.outer_strain = magnitude + beta * force / stiffness
        history.outer_stress = stress + beta * force
    history.activation_strain = magnitude - stress / stiffness
    if direction > 0.0:
        trial.positive = history
    else:
        trial.negative = history
    state.sig_t = direction * stress
    state.tangent_t = post_activation
