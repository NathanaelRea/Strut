from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from std.math import abs


comptime STRAIN_EPSILON = 2.220446049250313e-16


def sma_set_trial(mat: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64):
    state.eps_t = strain
    var delta = strain - state.eps_c
    # OpenSees leaves the prior trial stress, tangent and fraction in these cases.
    if strain == 0.0 or delta == 0.0:
        return

    var sign = 1.0 if strain > 0.0 else -1.0
    var deformation = sign * strain
    var committed_stress = sign * state.sig_c
    var modulus = mat.p0
    var transformation_strain = mat.p1
    var fraction = state.eps_p_c
    var tangent = modulus

    if sign * delta > 0.0:
        var start = mat.p2
        var finish = mat.p3
        if deformation <= start / modulus + fraction * transformation_strain:
            pass
        elif deformation >= finish / modulus + transformation_strain:
            fraction = 1.0
        else:
            var anchor = max(start, committed_stress)
            var denominator = (
                -finish
                + fraction * modulus * transformation_strain
                - modulus * transformation_strain
                + anchor
            )
            var derivative = (
                -(1.0 - fraction)
                * modulus
                / ((1.0 - fraction) * (-modulus * transformation_strain) + anchor - finish)
            )
            fraction = (
                fraction * modulus * deformation
                - fraction * finish
                - modulus * deformation
                + anchor
            ) / denominator
            tangent = modulus * (1.0 - transformation_strain * derivative)
    else:
        var start = mat.p4
        var finish = mat.p5
        if deformation >= start / modulus + fraction * transformation_strain:
            pass
        elif deformation < finish / modulus:
            fraction = 0.0
        else:
            var anchor = min(start, committed_stress)
            var derivative = (
                fraction * modulus / (fraction * modulus * transformation_strain + anchor - finish)
            )
            fraction = (fraction * modulus * deformation - fraction * finish) / (
                -finish + fraction * modulus * transformation_strain + anchor
            )
            tangent = modulus * (1.0 - transformation_strain * derivative)

    state.eps_p_t = fraction
    state.sig_t = modulus * (strain - sign * fraction * transformation_strain)
    state.tangent_t = tangent


@fieldwise_init
struct ASDSMAPhase(ImplicitlyCopyable):
    var upper_strain: Float64
    var upper_stress: Float64
    var lower_strain: Float64
    var lower_stress: Float64
    var activation_strain: Float64
    var upper_activated: Bool
    var elastic_lower: Bool

    def __init__(out self, k1: Float64, force: Float64, beta: Float64):
        self.upper_strain = force / k1
        self.upper_stress = force
        self.lower_strain = (1.0 - beta) * self.upper_strain
        self.lower_stress = (1.0 - beta) * force
        self.activation_strain = 0.0
        self.upper_activated = False
        self.elastic_lower = False

    def reset_upper(mut self, activation: Float64, force: Float64):
        self.upper_strain = activation
        self.upper_stress = force


@fieldwise_init
struct ASDSMAHistory(ImplicitlyCopyable):
    var positive: ASDSMAPhase
    var negative: ASDSMAPhase

    def __init__(out self, k1: Float64, force: Float64, beta: Float64):
        self.positive = ASDSMAPhase(k1, force, beta)
        self.negative = self.positive


def _asd_sma_response(
    mat: UniMaterialDefinition,
    committed: ASDSMAPhase,
    mut trial: ASDSMAPhase,
    strain: Float64,
    delta: Float64,
    committed_stress: Float64,
    stress: Float64,
    tangent: Float64,
    unchanged_delta: Float64,
) -> Tuple[Float64, Float64]:
    var k1 = mat.p0
    var k2 = mat.p1
    var k3 = mat.p2
    var force = mat.p3
    var beta = mat.p4
    var activation = force / k1
    var elastic_stress = strain * k1

    if committed.lower_strain <= strain <= committed.upper_strain:
        if delta == unchanged_delta:
            return (stress, tangent)
        if delta < 0.0:
            if trial.upper_activated:
                var stress = committed_stress + delta * k3
                trial.upper_strain = (elastic_stress - stress - k2 * activation + force) / (k1 - k2)
                trial.upper_stress = k2 * trial.upper_strain - k2 * activation + force
                return (stress, k3)
            return (min(committed_stress + delta * k1, elastic_stress), k1)

        trial.elastic_lower = False
        if trial.upper_activated:
            var stress = min(committed_stress + delta * k1, elastic_stress)
            trial.upper_strain = (elastic_stress - stress - k2 * activation + force) / (k1 - k2)
            trial.upper_stress = k2 * trial.upper_strain - k2 * activation + force
            return (stress, k1)
        return (min((strain - committed.activation_strain) * k1, elastic_stress), k1)

    if strain > committed.upper_strain:
        trial.upper_activated = True
        trial.upper_stress = committed.upper_stress + (strain - committed.upper_strain) * k2
        trial.upper_strain = strain
        var intersection = (-k3 * trial.upper_strain + trial.upper_stress) / (k1 - k3)
        var lower_offset = force * (1.0 - beta) * (1.0 - k2 / k1)
        trial.lower_strain = (trial.upper_stress - trial.upper_strain * k3 - lower_offset) / (
            k2 - k3
        )
        trial.lower_stress = k2 * trial.lower_strain + lower_offset
        trial.elastic_lower = trial.lower_strain < intersection
        if trial.elastic_lower:
            trial.lower_strain = intersection
            trial.lower_stress = k1 * intersection
        trial.activation_strain = trial.upper_strain - trial.upper_stress / k3
        return (trial.upper_stress, k2)

    if elastic_stress <= committed.lower_stress and trial.elastic_lower:
        var stress = min((strain - committed.activation_strain) * k1, elastic_stress)
        trial.reset_upper(activation, force)
        trial.activation_strain = strain - stress / k1
        return (stress, k1)

    trial.lower_stress = committed.lower_stress + (strain - committed.lower_strain) * k2
    trial.lower_strain = strain
    trial.upper_strain = strain + beta * force / k1
    trial.upper_stress = trial.lower_stress + beta * force
    trial.activation_strain = trial.lower_strain - trial.lower_stress / k1
    return (trial.lower_stress, k2)


def asd_sma_set_trial(
    mat: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var delta = strain - state.eps_c
    if abs(delta) < STRAIN_EPSILON:
        return
    state.eps_t = strain
    var committed = state.asd_sma[0]
    ref trial = state.asd_sma[1]
    var activation = mat.p3 / mat.p0
    if abs(strain) <= (1.0 - mat.p4) * mat.p3 / mat.p0:
        state.sig_t = mat.p0 * strain
        state.tangent_t = mat.p0
        trial.positive.reset_upper(activation, mat.p3)
        trial.negative.reset_upper(activation, mat.p3)
        trial.positive.upper_activated = False
        trial.negative.upper_activated = False
    elif strain >= 0.0:
        trial.negative.reset_upper(activation, mat.p3)
        var response = _asd_sma_response(
            mat,
            committed.positive,
            trial.positive,
            strain,
            delta,
            state.sig_c,
            state.sig_t,
            state.tangent_t,
            STRAIN_EPSILON,
        )
        state.sig_t = response[0]
        state.tangent_t = response[1]
    else:
        trial.positive.reset_upper(activation, mat.p3)
        var response = _asd_sma_response(
            mat,
            committed.negative,
            trial.negative,
            -strain,
            -delta,
            -state.sig_c,
            -state.sig_t,
            state.tangent_t,
            -STRAIN_EPSILON,
        )
        state.sig_t = -response[0]
        state.tangent_t = response[1]
