from std.math import exp
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct UVCUniaxialHistory(ImplicitlyCopyable, Movable):
    var plastic_strain: Float64
    var backstress: SIMD[DType.float64, 8]

    def __init__(out self):
        self.plastic_strain = 0.0
        self.backstress = SIMD[DType.float64, 8](0.0)


def _flow_sign(stress_radius: Float64) -> Float64:
    return Float64(Int(stress_radius > 0.0) - Int(stress_radius < 0.0))


def uvc_uniaxial_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var modulus = definition.p0
    var initial_yield = definition.p1
    var hardening_limit = definition.p2
    var hardening_rate = definition.p3
    var softening_limit = definition.p4
    var softening_rate = definition.p5
    ref parameters = definition.parameters.value()[]
    var count = len(parameters) // 2
    ref committed = state.uvc_uniaxial[0]
    ref trial = state.uvc_uniaxial[1]
    trial = committed
    state.eps_t = strain
    var stress = state.sig_c + modulus * (strain - state.eps_c)
    var backstress = 0.0
    for i in range(count):
        backstress += committed.backstress[i]
    var radius = stress - backstress
    var eq_plastic = committed.plastic_strain
    var hardening_exp = exp(-hardening_rate * eq_plastic)
    var softening_exp = exp(-softening_rate * eq_plastic)
    var hardening = hardening_limit * (1.0 - hardening_exp)
    var softening = softening_limit * (1.0 - softening_exp)
    var strength = initial_yield + hardening - softening
    var yield_residual = radius * radius - strength * strength
    var tolerance = 1.0e-9
    var converged = not (yield_residual > tolerance)
    var plastic_total = 0.0
    var iterations = 0
    while not converged and iterations < 1000:
        iterations += 1
        var direction = _flow_sign(radius)
        var residual_slope = modulus
        for i in range(count):
            residual_slope = (
                residual_slope
                + parameters[2 * i]
                - direction * parameters[2 * i + 1] * trial.backstress[i]
            )
        var derivative = (
            2.0 * radius * residual_slope
            + direction * 2.0 * strength * hardening_limit * hardening_rate * hardening_exp
            - direction * 2.0 * strength * softening_limit * softening_rate * softening_exp
        )
        var increment = yield_residual / derivative
        var cap = abs(stress / modulus)
        if abs(increment) > cap:
            increment = _flow_sign(increment) * 0.95 * cap
        plastic_total += increment
        eq_plastic = committed.plastic_strain + abs(plastic_total)
        stress -= modulus * increment
        hardening_exp = exp(-hardening_rate * eq_plastic)
        softening_exp = exp(-softening_rate * eq_plastic)
        hardening = hardening_limit * (1.0 - hardening_exp)
        softening = softening_limit * (1.0 - softening_exp)
        strength = initial_yield + hardening - softening
        backstress = 0.0
        for i in range(count):
            var rate = parameters[2 * i + 1]
            var limit = direction * parameters[2 * i] / rate
            trial.backstress[i] = limit - (limit - committed.backstress[i]) * exp(
                -rate * (eq_plastic - committed.plastic_strain)
            )
            backstress += trial.backstress[i]
        radius = stress - backstress
        yield_residual = radius * radius - strength * strength
        converged = abs(yield_residual) < tolerance

    trial.plastic_strain = eq_plastic
    state.sig_t = stress
    state.tangent_t = modulus
    if iterations != 0:
        var direction = _flow_sign(radius)
        var plastic_slope = hardening_rate * (hardening_limit - hardening) - softening_rate * (
            softening_limit - softening
        )
        for i in range(count):
            var rate = parameters[2 * i + 1]
            plastic_slope += rate * (parameters[2 * i] / rate - direction * trial.backstress[i])
        state.tangent_t = modulus * plastic_slope / (modulus + plastic_slope)
