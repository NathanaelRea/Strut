from std.ffi import external_call

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct BondSP01History(ImplicitlyCopyable):
    var return_slip: Float64
    var return_stress: Float64
    var tension_max: Float64
    var compression_min: Float64
    var direction: Int
    var yielded: Bool

    def __init__(out self):
        self = Self(0.0, 0.0, 0.0, 0.0, 0, False)


def _power(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


def _bond_envelope(
    definition: UniMaterialDefinition,
    mut history: BondSP01History,
    mut tangent: Float64,
    slip: Float64,
    stiffness: Float64,
) -> Float64:
    var magnitude = abs(slip)
    if magnitude < 2.220446049250313e-16:
        tangent = stiffness
        return 0.0
    var yield_slip = definition.p1
    var direction = 1.0 if slip > 0.0 else -1.0
    if magnitude <= yield_slip:
        tangent = stiffness
        return slip * stiffness
    history.yielded = True
    if magnitude >= definition.p3:
        tangent = 0.0
        return direction * definition.p2
    var hardening = definition.p4
    var exponent = 1.01
    var ultimate = (definition.p3 - yield_slip) / yield_slip
    var relative = (magnitude - yield_slip) / yield_slip
    var ratio = relative / (ultimate - relative)
    var power = _power(1.0 / ultimate / hardening, exponent) + _power(ratio, exponent)
    var stress_factor = ratio / _power(power, 1.0 / exponent)
    var unfactored_tangent = _power(ultimate, 1.0 - exponent) / _power(hardening, exponent)
    tangent = (
        unfactored_tangent
        / _power(ultimate - relative, 2.0)
        / _power(power, 1.0 / exponent + 1.0)
        * stiffness
    )
    return direction * (definition.p0 + stress_factor * (definition.p2 - definition.p0))


def _bond_reload(
    curvature: Float64,
    stiffness: Float64,
    slip: Float64,
    origin: Float64,
    target_slip: Float64,
    target_stress: Float64,
    origin_stress: Float64,
) -> Tuple[Float64, Float64]:
    var yield_slip = target_stress / stiffness
    var ultimate = (target_slip - origin) / yield_slip
    var relative = (slip - origin) / yield_slip
    var ratio = relative / (ultimate - relative)
    var exponent = curvature + (1.01 - curvature) * _power(
        (slip - origin) / (target_slip - origin), 1.0 / curvature / curvature
    )
    var power = _power(1.0 / ultimate, exponent) + _power(ratio, exponent)
    var stress = ratio / _power(power, 1.0 / exponent) * (target_stress - origin_stress)
    var tangent = (
        _power(ultimate, 1.0 - exponent)
        / _power(ultimate - relative, 2.0)
        / _power(power, 1.0 / exponent + 1.0)
        * stiffness
    )
    return (stress + origin_stress, tangent)


def bond_sp01_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, slip: Float64
):
    state.eps_t = slip
    state.bond_sp01[1] = state.bond_sp01[0]
    ref trial = state.bond_sp01[1]
    var increment = slip - state.eps_c
    if abs(increment) <= 2.220446049250313e-16:
        state.sig_t = state.sig_c
        state.tangent_t = state.tangent_c
        return
    var stiffness = definition.p0 / definition.p1
    var direction = 1 if increment > 0.0 else -1
    if trial.direction == 0:
        state.sig_t = _bond_envelope(definition, trial, state.tangent_t, slip, stiffness)
        trial.direction = direction
        var virgin_slip = _power(12.0 / 30.0, 1.0 / 0.4) * 0.04
        if direction > 0:
            state.bond_sp01[0].compression_min = -virgin_slip
        else:
            state.bond_sp01[0].tension_max = virgin_slip
        return
    var previously_yielded = trial.yielded
    if direction != trial.direction:
        trial.direction = direction
        trial.return_slip = state.eps_c
        trial.return_stress = state.sig_c
        if direction < 0:
            trial.tension_max = max(trial.tension_max, state.eps_c)
        else:
            trial.compression_min = min(trial.compression_min, state.eps_c)
    var extreme = trial.tension_max if direction > 0 else trial.compression_min
    if not previously_yielded or (slip - extreme) * Float64(direction) >= 0.0:
        state.sig_t = _bond_envelope(definition, trial, state.tangent_t, slip, stiffness)
        return
    var target = _bond_envelope(definition, trial, state.tangent_t, extreme, stiffness)
    var origin = trial.return_slip
    var origin_stress = trial.return_stress
    var zero_stress = origin - origin_stress / stiffness
    if (zero_stress - origin) * Float64(direction) > 0.0:
        if (slip - zero_stress) * Float64(direction) < 0.0:
            state.sig_t = origin_stress * (slip - zero_stress) / (origin - zero_stress)
            state.tangent_t = stiffness
            return
        origin = zero_stress
        origin_stress = 0.0
    var response = _bond_reload(
        definition.p5, stiffness, slip, origin, extreme, target, origin_stress
    )
    state.sig_t = response[0]
    state.tangent_t = response[1]
