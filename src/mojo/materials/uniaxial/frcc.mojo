from std.ffi import external_call
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct FRCCStep(ImplicitlyCopyable):
    var compression_residual_strain: Float64
    var compression_extreme_strain: Float64
    var compression_extreme_stress: Float64
    var compression_return_strain: Float64
    var compression_return_stress: Float64
    var compression_zero_strain: Float64
    var compression_rejoin_strain: Float64
    var compression_offset: Float64
    var compression_unloading: Int
    var compression_unload_strain: Float64
    var compression_unload_stress: Float64
    var compression_transition_strain: Float64
    var compression_transition_stress: Float64
    var compression_crack_strain: Float64
    var compression_crack_stress: Float64
    var tension_residual_strain: Float64
    var tension_extreme_strain: Float64
    var tension_extreme_stress: Float64
    var tension_return_strain: Float64
    var tension_return_stress: Float64
    var tension_zero_strain: Float64
    var tension_rejoin_strain: Float64
    var tension_offset: Float64
    var tension_unloading: Int
    var tension_unload_strain: Float64
    var tension_unload_stress: Float64
    var tension_transition_strain: Float64
    var tension_transition_stress: Float64
    var tension_crack_strain: Float64
    var tension_crack_stress: Float64
    var reloading_slope: Float64
    var tension_visited: Int
    var compression_closing: Int
    var compression_visited: Int
    var tension_closing: Int
    var compression_crack_active: Int
    var tension_crack_active: Int

    def __init__(out self):
        self = Self(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            0,
            0,
            0,
            0,
        )


@fieldwise_init
struct FRCCEnvelope(ImplicitlyCopyable):
    var compression_peak: Float64
    var compression_strength: Float64
    var compression_ultimate: Float64
    var compression_shape: Float64
    var compression_exponent: Float64
    var spalling_ratio: Float64
    var tension_hardening: Float64
    var descending_secant: Float64
    var descending_exponent: Float64
    var descending_scale: Float64
    var crack_limit: Float64

    def __init__(out self, definition: UniMaterialDefinition):
        ref p = definition.parameters.value()[]
        var elastic = p[0]
        self.compression_peak = p[14] if p[14] <= 0.0 else -p[14]
        self.compression_strength = p[15] if p[15] <= 0.0 else -p[15]
        self.compression_ultimate = p[16] if p[16] <= 0.0 else -p[16]
        self.compression_shape = elastic * p[14] / p[15]
        self.compression_exponent = p[23]
        var ratio = p[16] / p[14]
        var denom = _denominator(self.compression_exponent, ratio, self.compression_shape)
        var y = self.compression_shape * ratio / denom
        var z = (1.0 - _pow(ratio, self.compression_exponent)) / _pow(denom, 2.0)
        self.spalling_ratio = ratio - y / self.compression_shape / z
        self.tension_hardening = (p[4] - p[2]) / (p[3] - p[1])
        self.descending_secant = (p[6] - p[4]) / (p[5] - p[3])
        var exponent = (-p[7] - self.descending_secant) / (self.descending_secant - elastic)
        if exponent < 0.0:
            exponent = 0.00001
        if exponent > 300.0:
            exponent = 300.0
        self.descending_exponent = exponent
        self.descending_scale = (self.descending_secant - elastic) / _pow(
            abs(p[5] - p[3]), exponent
        )
        self.crack_limit = p[5] + p[6] / p[7]


struct FRCCHistory(ImplicitlyCopyable):
    var committed: FRCCStep
    var trial: FRCCStep
    var envelope: FRCCEnvelope
    var failed_tension: Int
    var failed_compression: Int

    def __init__(out self, definition: UniMaterialDefinition):
        self.committed = FRCCStep()
        self.trial = self.committed
        self.envelope = FRCCEnvelope(definition)
        self.failed_tension = 0
        self.failed_compression = 0


def _pow(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


def _denominator(r: Float64, x: Float64, n: Float64) -> Float64:
    if r != 1.0:
        return 1.0 + (n - r / (r - 1.0)) * x + _pow(x, r) / (r - 1.0)
    return 1.0 + (n - 1.0 + external_call["log", Float64](x)) * x


def _reduction(
    strain: Float64, ultimate: Float64, stiffness: Float64, parameter: Float64
) -> Float64:
    return stiffness * parameter / (abs(strain / ultimate) + parameter)


def _target(
    strain: Float64, residual: Float64, stress: Float64, factor: Float64
) -> Tuple[Float64, Float64]:
    var target_stress = stress * factor
    return (target_stress, target_stress / (strain - residual))


def _invalid_magnitude(value: Float64) -> Bool:
    return abs(value) > Float64.MAX_FINITE or abs(value) < 2.2250738585072014e-308


def _interpolate(
    start: Float64,
    start_stress: Float64,
    initial: Float64,
    end: Float64,
    end_stress: Float64,
    final: Float64,
    strain: Float64,
) -> Tuple[Float64, Float64]:
    var span = end - start
    var offset = strain - start
    var secant = (end_stress - start_stress) / span
    var exponent = 0.0
    var scale = 0.0
    if _invalid_magnitude(secant):
        secant = initial
    else:
        exponent = (final - secant) / (secant - initial)
        scale = (secant - initial) / _pow(abs(span), exponent)
    var power = _pow(abs(offset), exponent)
    if (
        exponent < 0.0
        or exponent > 100.0
        or _invalid_magnitude(scale)
        or _pow(abs(span), exponent) == 0.0
        or _invalid_magnitude(power)
    ):
        return (start_stress + offset * secant, secant)
    else:
        return (
            start_stress + offset * (initial + scale * power),
            initial + scale * (exponent + 1.0) * power,
        )


def _compression(
    m: FRCCEnvelope,
    elastic: Float64,
    strain: Float64,
    offset: Float64,
) -> Tuple[Float64, Float64]:
    var exponent = m.compression_exponent
    var shape = m.compression_shape
    var peak = m.compression_peak
    var ultimate = m.compression_ultimate
    if strain >= ultimate - offset:
        var ratio = abs((strain - offset) / peak)
        var denom = _denominator(exponent, ratio, shape)
        return (
            m.compression_strength * shape * ratio / denom,
            elastic * (1.0 - _pow(ratio, exponent)) / _pow(denom, 2.0),
        )
    else:
        var ratio = abs((ultimate - offset) / peak)
        var denom = _denominator(exponent, ratio, shape)
        var y = shape * ratio / denom
        var z = (1.0 - _pow(ratio, exponent)) / _pow(denom, 2.0)
        return (
            m.compression_strength * (y + shape * z * abs((strain - ultimate) / peak)),
            elastic * z,
        )


def _tension(
    mut m: FRCCEnvelope,
    p: List[Float64],
    strain: Float64,
    offset: Float64,
) -> Tuple[Float64, Float64]:
    var elastic = p[0]
    var crack_strain = p[1] - offset
    var peak_strain = p[3] - offset
    var ultimate_strain = p[5] - offset
    if strain <= crack_strain:
        return _interpolate(-offset, 0.0, elastic, crack_strain, p[2], m.tension_hardening, strain)
    elif strain <= peak_strain:
        return (p[2] + m.tension_hardening * (strain - crack_strain), m.tension_hardening)
    elif strain <= ultimate_strain:
        if _invalid_magnitude(m.descending_secant):
            m.descending_secant = elastic
            m.descending_exponent = 0.0
            m.descending_scale = 0.0
        var exponent = m.descending_exponent
        var scale = m.descending_scale
        var power = _pow(abs(p[5] - p[3]), exponent)
        if (
            exponent < 0.0
            or exponent > 100.0
            or _invalid_magnitude(scale)
            or _invalid_magnitude(power)
        ):
            return (p[4] + (strain - peak_strain) * m.descending_secant, m.descending_secant)
        else:
            var current = _pow(abs(strain - peak_strain), exponent)
            return (
                p[4] + (strain - peak_strain) * (elastic + scale * current),
                elastic + scale * (exponent + 1.0) * current,
            )
    elif strain <= m.crack_limit:
        return (-p[7] * (strain - ultimate_strain) + p[6], -p[7])
    else:
        return (0.0, 0.0)


def frcc_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref history = state.frcc[0]
    history.trial = history.committed
    ref step = history.trial
    ref m = history.envelope
    ref p = definition.parameters.value()[]
    var elastic = p[0]
    state.eps_t = strain
    if abs(strain - state.eps_c) < 2.220446049250313e-16:
        state.sig_t = state.sig_c
        state.tangent_t = state.tangent_c
        return
    var secant: Float64
    var unload_slope: Float64
    var crack_slope: Float64
    var target_stress: Float64
    var target_slope: Float64
    var compression_crack: Float64
    var tension_crack: Float64
    if strain > m.crack_limit:
        history.failed_tension = 1
        history.failed_compression = 0
    if strain < (m.spalling_ratio * m.compression_peak):
        history.failed_tension = 1
        history.failed_compression = 1
    if history.failed_compression == 1:
        state.sig_t = 0.0
        state.tangent_t = 0.0
    else:
        if strain < 0.0:
            if strain > state.eps_c:
                step.tension_closing = 0
                step.tension_crack_active = 0
                step.compression_unloading = 1
                secant = _reduction(
                    step.compression_extreme_strain, m.compression_ultimate, elastic, p[19]
                )
                step.compression_zero_strain = (
                    step.compression_return_strain - step.compression_return_stress / secant
                )
                if step.compression_zero_strain >= 0.0:
                    step.compression_zero_strain = 0.0
                    step.tension_visited = 0
                    step.compression_closing = 1
                else:
                    step.compression_closing = 0
                if strain <= step.compression_zero_strain:
                    unload_slope = _reduction(
                        step.compression_extreme_strain, m.compression_ultimate, elastic, p[20]
                    )
                    if history.failed_tension == 1:
                        unload_slope = 0.0
                    state.sig_t, state.tangent_t = _interpolate(
                        step.compression_return_strain,
                        step.compression_return_stress,
                        elastic,
                        step.compression_zero_strain,
                        0.0,
                        unload_slope,
                        strain,
                    )
                    step.compression_unload_strain = strain
                    step.compression_unload_stress = state.sig_t
                else:
                    if history.failed_tension == 1:
                        step.compression_closing = 1
                        step.tension_closing = 0
                        state.sig_t = 0.0
                        state.tangent_t = 0.0
                    else:
                        step.compression_closing = 1
                        step.tension_closing = 0
                        if step.tension_visited == 0:
                            step.tension_offset = p[21] * abs(step.compression_extreme_strain)
                            unload_slope = _reduction(
                                step.compression_extreme_strain,
                                m.compression_ultimate,
                                elastic,
                                p[20],
                            )
                            state.sig_t, state.tangent_t = _tension(m, p, 0.0, step.tension_offset)
                            if step.compression_crack_active == 0:
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.compression_zero_strain,
                                    0.0,
                                    unload_slope,
                                    0.0,
                                    state.sig_t,
                                    state.tangent_t,
                                    strain,
                                )
                            else:
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.compression_crack_strain,
                                    step.compression_crack_stress,
                                    unload_slope,
                                    0.0,
                                    state.sig_t,
                                    state.tangent_t,
                                    strain,
                                )
                        else:
                            unload_slope = _reduction(
                                step.compression_extreme_strain,
                                m.compression_ultimate,
                                elastic,
                                p[20],
                            )
                            target_stress, target_slope = _target(
                                step.tension_extreme_strain,
                                step.tension_residual_strain,
                                step.tension_extreme_stress,
                                p[9],
                            )
                            if step.compression_crack_active == 0:
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.compression_zero_strain,
                                    0.0,
                                    unload_slope,
                                    step.tension_extreme_strain,
                                    target_stress,
                                    target_slope,
                                    strain,
                                )
                            else:
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.compression_crack_strain,
                                    step.compression_crack_stress,
                                    unload_slope,
                                    step.tension_extreme_strain,
                                    target_stress,
                                    target_slope,
                                    strain,
                                )
                    step.compression_transition_strain = strain
                    step.compression_transition_stress = state.sig_t
            else:
                if strain >= step.compression_rejoin_strain and step.compression_unloading == 1:
                    if strain >= step.compression_extreme_strain:
                        if (
                            strain <= step.compression_unload_strain
                            and step.compression_closing == 0
                            and step.tension_closing == 0
                        ):
                            target_stress, target_slope = _target(
                                step.compression_extreme_strain,
                                step.compression_residual_strain,
                                step.compression_extreme_stress,
                                p[18],
                            )
                            state.sig_t, state.tangent_t = _interpolate(
                                step.compression_unload_strain,
                                step.compression_unload_stress,
                                elastic,
                                step.compression_extreme_strain,
                                target_stress,
                                target_slope,
                                strain,
                            )
                            step.compression_return_strain = strain
                            step.compression_return_stress = state.sig_t
                            step.reloading_slope = state.tangent_t
                        if step.compression_closing == 1:
                            if history.failed_tension == 1:
                                step.compression_crack_active = 0
                                target_stress, target_slope = _target(
                                    step.compression_extreme_strain,
                                    step.compression_residual_strain,
                                    step.compression_extreme_stress,
                                    p[18],
                                )
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.compression_transition_strain,
                                    0.0,
                                    0.0,
                                    step.compression_extreme_strain,
                                    target_stress,
                                    target_slope,
                                    strain,
                                )
                                step.compression_return_strain = strain
                                step.compression_return_stress = state.sig_t
                                step.reloading_slope = state.tangent_t
                            else:
                                compression_crack = (
                                    step.compression_transition_strain
                                    - step.compression_transition_stress / elastic
                                )
                                crack_slope = _reduction(
                                    step.compression_extreme_strain,
                                    m.compression_ultimate,
                                    elastic,
                                    p[22],
                                )
                                if strain >= compression_crack:
                                    step.compression_crack_active = 1
                                    state.sig_t, state.tangent_t = _interpolate(
                                        step.compression_transition_strain,
                                        step.compression_transition_stress,
                                        elastic,
                                        compression_crack,
                                        0.0,
                                        crack_slope,
                                        strain,
                                    )
                                    step.compression_crack_strain = strain
                                    step.compression_crack_stress = state.sig_t
                                else:
                                    step.compression_crack_active = 0
                                    target_stress, target_slope = _target(
                                        step.compression_extreme_strain,
                                        step.compression_residual_strain,
                                        step.compression_extreme_stress,
                                        p[18],
                                    )
                                    state.sig_t, state.tangent_t = _interpolate(
                                        compression_crack,
                                        0.0,
                                        crack_slope,
                                        step.compression_extreme_strain,
                                        target_stress,
                                        target_slope,
                                        strain,
                                    )
                                    step.compression_return_strain = strain
                                    step.compression_return_stress = state.sig_t
                                    step.reloading_slope = state.tangent_t
                        if step.tension_closing == 1:
                            unload_slope = _reduction(
                                step.tension_extreme_strain, p[5], elastic, p[11]
                            )
                            target_stress, target_slope = _target(
                                step.compression_extreme_strain,
                                step.compression_residual_strain,
                                step.compression_extreme_stress,
                                p[18],
                            )
                            if step.tension_crack_active == 0:
                                if history.failed_tension == 1:
                                    state.sig_t, state.tangent_t = _interpolate(
                                        step.tension_return_strain,
                                        0.0,
                                        0.0,
                                        step.compression_extreme_strain,
                                        target_stress,
                                        target_slope,
                                        strain,
                                    )
                                else:
                                    state.sig_t, state.tangent_t = _interpolate(
                                        step.tension_zero_strain,
                                        0.0,
                                        unload_slope,
                                        step.compression_extreme_strain,
                                        target_stress,
                                        target_slope,
                                        strain,
                                    )
                            else:
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.tension_crack_strain,
                                    step.tension_crack_stress,
                                    unload_slope,
                                    step.compression_extreme_strain,
                                    target_stress,
                                    target_slope,
                                    strain,
                                )
                            step.compression_return_strain = strain
                            step.compression_return_stress = state.sig_t
                            step.reloading_slope = state.tangent_t
                    else:
                        step.compression_closing = 0
                        step.compression_visited = 1
                        step.tension_closing = 0
                        step.tension_crack_active = 0
                        state.sig_t, state.tangent_t = _compression(
                            m,
                            elastic,
                            step.compression_rejoin_strain,
                            step.compression_offset,
                        )
                        target_stress, _ = _target(
                            step.compression_extreme_strain,
                            step.compression_residual_strain,
                            step.compression_extreme_stress,
                            p[18],
                        )
                        state.sig_t, state.tangent_t = _interpolate(
                            step.compression_extreme_strain,
                            target_stress,
                            step.reloading_slope,
                            step.compression_rejoin_strain,
                            state.sig_t,
                            state.tangent_t,
                            strain,
                        )
                        step.compression_return_strain = strain
                        step.compression_return_stress = state.sig_t
                else:
                    step.compression_visited = 1
                    step.compression_unloading = 0
                    state.sig_t, state.tangent_t = _compression(
                        m, elastic, strain, step.compression_offset
                    )
                    step.compression_extreme_strain = strain
                    step.compression_extreme_stress = state.sig_t
                    step.compression_return_strain = strain
                    step.compression_return_stress = state.sig_t
                    step.compression_rejoin_strain = p[17] * step.compression_extreme_strain
                    secant = _reduction(
                        step.compression_extreme_strain, m.compression_ultimate, elastic, p[19]
                    )
                    step.compression_residual_strain = (
                        step.compression_extreme_strain - step.compression_extreme_stress / secant
                    )
                    if step.compression_residual_strain > 0.0:
                        step.compression_residual_strain = 0.0
        else:
            if history.failed_tension == 1:
                if strain < state.eps_c:
                    step.tension_closing = 1
                    if step.compression_visited == 0:
                        step.compression_offset = p[21] * step.tension_extreme_strain
                        state.sig_t, state.tangent_t = _compression(
                            m, elastic, 0.0, step.compression_offset
                        )
                        if step.tension_crack_active == 0:
                            state.sig_t, state.tangent_t = _interpolate(
                                step.tension_return_strain,
                                0.0,
                                0.0,
                                0.0,
                                state.sig_t,
                                state.tangent_t,
                                strain,
                            )
                        else:
                            state.sig_t, state.tangent_t = _interpolate(
                                step.tension_crack_strain,
                                step.tension_crack_stress,
                                0.0,
                                0.0,
                                state.sig_t,
                                state.tangent_t,
                                strain,
                            )
                    else:
                        target_stress, target_slope = _target(
                            step.compression_extreme_strain,
                            step.compression_residual_strain,
                            step.compression_extreme_stress,
                            p[18],
                        )
                        if step.tension_crack_active == 0:
                            state.sig_t, state.tangent_t = _interpolate(
                                step.tension_return_strain,
                                0.0,
                                0.0,
                                step.compression_extreme_strain,
                                target_stress,
                                target_slope,
                                strain,
                            )
                        else:
                            state.sig_t, state.tangent_t = _interpolate(
                                step.tension_crack_strain,
                                step.tension_crack_stress,
                                0.0,
                                step.compression_extreme_strain,
                                target_stress,
                                target_slope,
                                strain,
                            )
                    step.tension_transition_strain = strain
                    step.tension_transition_stress = state.sig_t
                else:
                    if step.tension_closing == 1:
                        tension_crack = (
                            step.tension_transition_strain
                            - step.tension_transition_stress / elastic
                        )
                        if strain <= tension_crack:
                            step.tension_crack_active = 1
                            state.sig_t, state.tangent_t = _interpolate(
                                step.tension_transition_strain,
                                step.tension_transition_stress,
                                elastic,
                                tension_crack,
                                0.0,
                                0.0,
                                strain,
                            )
                            step.tension_crack_strain = strain
                            step.tension_crack_stress = state.sig_t
                        else:
                            step.tension_crack_active = 0
                            state.sig_t = 0.0
                            state.tangent_t = 0.0
                            step.tension_return_strain = strain
                    else:
                        state.sig_t = 0.0
                        state.tangent_t = 0.0
                        step.tension_return_strain = strain
            else:
                if strain < state.eps_c:
                    step.compression_closing = 0
                    step.compression_crack_active = 0
                    step.tension_unloading = 1
                    secant = _reduction(step.tension_extreme_strain, p[5], elastic, p[10])
                    step.tension_zero_strain = (
                        step.tension_return_strain - step.tension_return_stress / secant
                    )
                    if step.tension_zero_strain < 0.0:
                        step.tension_zero_strain = 0.0
                        step.tension_closing = 1
                    else:
                        step.tension_closing = 0
                    if strain >= step.tension_zero_strain:
                        unload_slope = _reduction(step.tension_extreme_strain, p[5], elastic, p[11])
                        state.sig_t, state.tangent_t = _interpolate(
                            step.tension_return_strain,
                            step.tension_return_stress,
                            elastic,
                            step.tension_zero_strain,
                            0.0,
                            unload_slope,
                            strain,
                        )
                        step.tension_unload_strain = strain
                        step.tension_unload_stress = state.sig_t
                    else:
                        step.tension_closing = 1
                        step.compression_closing = 0
                        if step.compression_visited == 0:
                            step.compression_offset = p[12] * step.tension_extreme_strain
                            unload_slope = _reduction(
                                step.tension_extreme_strain, p[5], elastic, p[11]
                            )
                            state.sig_t, state.tangent_t = _compression(
                                m, elastic, 0.0, step.compression_offset
                            )
                            if step.tension_crack_active == 0:
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.tension_zero_strain,
                                    0.0,
                                    unload_slope,
                                    0.0,
                                    state.sig_t,
                                    state.tangent_t,
                                    strain,
                                )
                            else:
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.tension_crack_strain,
                                    step.tension_crack_stress,
                                    unload_slope,
                                    0.0,
                                    state.sig_t,
                                    state.tangent_t,
                                    strain,
                                )
                        else:
                            unload_slope = _reduction(
                                step.tension_extreme_strain, p[5], elastic, p[11]
                            )
                            target_stress, target_slope = _target(
                                step.compression_extreme_strain,
                                step.compression_residual_strain,
                                step.compression_extreme_stress,
                                p[18],
                            )
                            if step.tension_crack_active == 0:
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.tension_zero_strain,
                                    0.0,
                                    unload_slope,
                                    step.compression_extreme_strain,
                                    target_stress,
                                    target_slope,
                                    strain,
                                )
                            else:
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.tension_crack_strain,
                                    step.tension_crack_stress,
                                    unload_slope,
                                    step.compression_extreme_strain,
                                    target_stress,
                                    target_slope,
                                    strain,
                                )
                        step.tension_transition_strain = strain
                        step.tension_transition_stress = state.sig_t
                else:
                    if strain <= step.tension_rejoin_strain and step.tension_unloading == 1:
                        if strain <= step.tension_extreme_strain:
                            if (
                                strain >= step.tension_unload_strain
                                and step.compression_closing == 0
                                and step.tension_closing == 0
                            ):
                                target_stress, target_slope = _target(
                                    step.tension_extreme_strain,
                                    step.tension_residual_strain,
                                    step.tension_extreme_stress,
                                    p[9],
                                )
                                state.sig_t, state.tangent_t = _interpolate(
                                    step.tension_unload_strain,
                                    step.tension_unload_stress,
                                    elastic,
                                    step.tension_extreme_strain,
                                    target_stress,
                                    target_slope,
                                    strain,
                                )
                                step.tension_return_strain = strain
                                step.tension_return_stress = state.sig_t
                                step.reloading_slope = state.tangent_t
                            if step.tension_closing == 1:
                                tension_crack = (
                                    step.tension_transition_strain
                                    - step.tension_transition_stress / elastic
                                )
                                crack_slope = _reduction(
                                    step.tension_extreme_strain, p[5], elastic, p[13]
                                )
                                if strain <= tension_crack:
                                    step.tension_crack_active = 1
                                    state.sig_t, state.tangent_t = _interpolate(
                                        step.tension_transition_strain,
                                        step.tension_transition_stress,
                                        elastic,
                                        tension_crack,
                                        0.0,
                                        crack_slope,
                                        strain,
                                    )
                                    step.tension_crack_strain = strain
                                    step.tension_crack_stress = state.sig_t
                                else:
                                    step.tension_crack_active = 0
                                    target_stress, target_slope = _target(
                                        step.tension_extreme_strain,
                                        step.tension_residual_strain,
                                        step.tension_extreme_stress,
                                        p[9],
                                    )
                                    state.sig_t, state.tangent_t = _interpolate(
                                        tension_crack,
                                        0.0,
                                        crack_slope,
                                        step.tension_extreme_strain,
                                        target_stress,
                                        target_slope,
                                        strain,
                                    )
                                    step.tension_return_strain = strain
                                    step.tension_return_stress = state.sig_t
                                    step.reloading_slope = state.tangent_t
                            if step.compression_closing == 1:
                                unload_slope = _reduction(
                                    step.compression_extreme_strain,
                                    m.compression_ultimate,
                                    elastic,
                                    p[20],
                                )
                                target_stress, target_slope = _target(
                                    step.tension_extreme_strain,
                                    step.tension_residual_strain,
                                    step.tension_extreme_stress,
                                    p[9],
                                )
                                if step.compression_crack_active == 0:
                                    state.sig_t, state.tangent_t = _interpolate(
                                        step.compression_zero_strain,
                                        0.0,
                                        unload_slope,
                                        step.tension_extreme_strain,
                                        target_stress,
                                        target_slope,
                                        strain,
                                    )
                                else:
                                    state.sig_t, state.tangent_t = _interpolate(
                                        step.compression_crack_strain,
                                        step.compression_crack_stress,
                                        unload_slope,
                                        step.tension_extreme_strain,
                                        target_stress,
                                        target_slope,
                                        strain,
                                    )
                                step.tension_return_strain = strain
                                step.tension_return_stress = state.sig_t
                                step.reloading_slope = state.tangent_t
                        else:
                            step.tension_visited = 1
                            step.compression_closing = 0
                            step.tension_closing = 0
                            step.compression_crack_active = 0
                            state.sig_t, state.tangent_t = _tension(
                                m, p, step.tension_rejoin_strain, step.tension_offset
                            )
                            target_stress, _ = _target(
                                step.tension_extreme_strain,
                                step.tension_residual_strain,
                                step.tension_extreme_stress,
                                p[9],
                            )
                            state.sig_t, state.tangent_t = _interpolate(
                                step.tension_extreme_strain,
                                target_stress,
                                step.reloading_slope,
                                step.tension_rejoin_strain,
                                state.sig_t,
                                state.tangent_t,
                                strain,
                            )
                            step.tension_return_strain = strain
                            step.tension_return_stress = state.sig_t
                    else:
                        step.tension_visited = 1
                        step.tension_unloading = 0
                        state.sig_t, state.tangent_t = _tension(m, p, strain, step.tension_offset)
                        step.tension_extreme_strain = strain
                        step.tension_extreme_stress = state.sig_t
                        step.tension_return_strain = strain
                        step.tension_return_stress = state.sig_t
                        step.tension_rejoin_strain = p[8] * step.tension_extreme_strain
                        secant = _reduction(step.tension_extreme_strain, p[5], elastic, p[10])
                        step.tension_residual_strain = (
                            step.tension_extreme_strain - step.tension_extreme_stress / secant
                        )
                        if step.tension_residual_strain < 0.0:
                            step.tension_residual_strain = 0.0
