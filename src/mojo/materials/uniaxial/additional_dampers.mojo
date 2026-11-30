from std.math import exp, pow

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from materials.uniaxial.viscous_damper import _apply_damper_gap, _vd_dormand_prince


def _oil_implicit_substeps(
    stiffness: Float64,
    damping: Float64,
    relief: Float64,
    ratio: Float64,
    velocity: Float64,
    acceleration: Float64,
    initial_force: Float64,
    dt: Float64,
    h: Float64,
) -> Float64:
    var force = initial_force
    var rate = velocity
    var step = 1
    while Float64(step) < dt / h + 1.0:
        rate += acceleration * h
        var loading = stiffness * rate * h
        var next = (loading + force) / (1.0 + stiffness * h / damping)
        if next > relief:
            if ratio == 0.0:
                next = relief
            else:
                next = (
                    loading + relief * (1.0 - ratio) * stiffness * h / (ratio * damping) + force
                ) / (1.0 + stiffness * h / (ratio * damping))
        if next < -relief:
            if ratio == 0.0:
                next = -relief
            else:
                next = (
                    loading - relief * (1.0 - ratio) * stiffness * h / (ratio * damping) + force
                ) / (1.0 + stiffness * h / (ratio * damping))
        force = next
        step += 1
    return force


def bilinear_oil_damper_set_trial(
    definition: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    strain_rate: Float64,
    dt: Float64,
):
    var stiffness = definition.p0
    var damping = definition.p1
    var relief = definition.p2
    var ratio = definition.p3
    var minimum_fraction = pow(0.5, definition.p8)
    var fraction = 1.0
    var acceleration = 0.0
    if abs(strain_rate) != 0.0 and dt > 0.0:
        acceleration = (strain_rate - state.vd_vel_c) / dt
    var force = state.sig_c

    if definition.p5 == 1.0:
        var velocity = state.vd_vel_c
        var accepted = 0.0
        while accepted < 1.0:
            var step = fraction * dt
            var next_velocity = velocity + acceleration * step
            var response = _vd_dormand_prince[oil=True](
                stiffness, damping, 1.0, velocity, next_velocity, force, step, relief, ratio
            )
            if (
                response.eps <= definition.p6
                or fraction == minimum_fraction
                or (abs(response.error) <= definition.p7)
            ):
                velocity = next_velocity
                force = response.yt
                accepted += fraction
            else:
                fraction = 0.5 * fraction if fraction > minimum_fraction else minimum_fraction
        if ratio == 0.0 and abs(force) > relief:
            force = -relief if force < 0.0 else relief
    elif definition.p5 == 2.0 and dt != 0.0:
        while True:
            var coarse = _oil_implicit_substeps(
                stiffness,
                damping,
                relief,
                ratio,
                state.vd_vel_c,
                acceleration,
                state.sig_c,
                dt,
                fraction * dt,
            )
            force = _oil_implicit_substeps(
                stiffness,
                damping,
                relief,
                ratio,
                state.vd_vel_c,
                acceleration,
                state.sig_c,
                dt,
                fraction / (fraction + 1.0) * dt,
            )
            var error = force - coarse
            if (
                abs(error / force) <= definition.p6
                or fraction == minimum_fraction
                or (abs(error) <= definition.p7)
            ):
                break
            fraction = 0.5 * fraction if fraction > minimum_fraction else minimum_fraction

    state.eps_t = state.eps_c
    state.sig_t = state.sig_c
    state.vd_pugr_t = state.vd_pugr_c
    state.vd_nugr_t = state.vd_nugr_c
    _apply_damper_gap(state, strain, definition.p4, force)
    state.eps_t = strain
    state.sig_t = force
    state.tangent_t = 0.0
    state.vd_vel_t = strain_rate


def maxwell_set_trial(
    definition: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    dt: Float64,
):
    var stiffness = definition.p0
    var relaxation = (definition.p1 / pow(definition.p3, definition.p2)) / stiffness
    var decay = exp(-dt / relaxation)
    var increment = state.sig_c * (decay - 1.0) + (
        (stiffness / 2.0) * (1.0 + decay) * (strain - state.eps_c)
    )
    state.eps_t = strain
    state.sig_t = increment + state.sig_c
    state.tangent_t = stiffness
    if definition.p4 != 0.0:
        state.damping_tangent = state.sig_t / strain


def hertzdamp_set_trial(
    definition: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    rate: Float64,
):
    state.eps_t = strain
    state.sig_t = 0.0
    state.tangent_t = 0.0
    if strain >= definition.p2:
        if state.tangent_c != 0.0:
            state.vd_pugr_t = 0.0
        return
    if state.tangent_c == 0.0 and rate < 0.0:
        # OpenSees retains the impact coefficient through a trial revert.
        state.vd_pugr_t = definition.p1 * definition.p0 / (-rate)
    var contact_stiffness = definition.p0 + state.vd_pugr_t * (-rate)
    var compression = -(strain - definition.p2)
    var exponent = definition.p3
    state.sig_t = -contact_stiffness * pow(compression, exponent)
    state.tangent_t = -exponent * contact_stiffness * pow(compression, exponent - 1.0)


def coulomb_damper_set_trial(
    definition: UniMaterialDefinition,
    mut state: UniMaterialPointState,
    strain: Float64,
    rate: Float64,
):
    var tolerance = definition.p2
    var friction = definition.p1
    var damping = friction / tolerance
    var method = Int(definition.p4)
    if (state.vd_vel_c > 0.0 and rate < -tolerance) or (state.vd_vel_c < 0.0 and rate > tolerance):
        state.coulomb_flips += 1
    state.vd_vel_t = rate
    state.eps_t = strain
    state.tangent_t = definition.p0
    var force = 0.0
    state.damping_tangent = 0.0
    if state.coulomb_flips > Int(definition.p5):
        var factor = pow(0.5, Float64((state.coulomb_flips + 1) // 2))
        if method == 1:
            state.damping_tangent = factor * damping
            force = state.damping_tangent * rate
        elif method == 2:
            if rate > tolerance:
                force = factor * friction
            elif rate < -tolerance:
                force = -factor * friction
        else:
            state.damping_tangent = definition.p3
            # The reference tests the configured tangent, rather than the method.
            if definition.p3 == 3.0:
                force = definition.p3 * rate
    elif -tolerance < rate < tolerance:
        state.damping_tangent = damping
        force = damping * rate
    elif rate > tolerance:
        force = friction
    elif rate < -tolerance:
        force = -friction
    state.sig_t = definition.p0 * strain + force
