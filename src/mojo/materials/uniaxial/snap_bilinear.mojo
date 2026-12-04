from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from materials.uniaxial.snap_damage import SnapDamageHistory


@fieldwise_init
struct BilinearStep(ImplicitlyCopyable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64
    var unloading_stiffness: Float64
    var positive_yield: Float64
    var negative_yield: Float64
    var positive_cap: Float64
    var negative_cap: Float64
    var positive_limit: Float64
    var negative_limit: Float64


struct SnapBilinearHistory(Copyable, Movable):
    var trial: BilinearStep
    var committed: BilinearStep
    var previous: BilinearStep
    var damage: SnapDamageHistory

    def __init__(out self, definition: UniMaterialDefinition):
        ref properties = definition.parameters.value()[]
        var modulus = properties[0]
        var positive_yield = properties[1]
        var negative_yield = properties[2]
        var hardening = properties[3] * modulus
        var positive_cap = properties[5]
        var negative_cap = properties[6]
        var initial = BilinearStep(
            0.0,
            0.0,
            modulus,
            modulus,
            positive_yield,
            negative_yield,
            positive_cap,
            negative_cap,
            positive_yield + hardening * (positive_cap - positive_yield / modulus),
            negative_yield + hardening * (negative_cap - negative_yield / modulus),
        )
        self.trial = initial
        self.committed = initial
        self.previous = initial
        self.damage = SnapDamageHistory(properties, 9, 3)

    def commit(mut self):
        self.previous = self.committed
        self.committed = self.trial
        for i in range(3):
            self.damage.commit(
                i, self.trial.strain, self.trial.stress, self.trial.unloading_stiffness
            )

    def revert(mut self):
        # The source rolls the accepted state back one extra step.
        self.trial = self.committed
        self.committed = self.previous
        self.damage.revert()

    def response(mut self, quantity: String) -> List[Float64]:
        if quantity == "damage":
            var result: List[Float64] = []
            for i in range(3):
                result.append(self.damage.response(i))
            return result^
        if quantity == "stiffness":
            return [self.trial.tangent]
        if quantity == "unloading":
            return [self.trial.unloading_stiffness]
        if quantity == "plastic":
            return [self.trial.strain - self.trial.stress / self.trial.unloading_stiffness]
        return []


def _cap_envelope(
    strain: Float64,
    yield_force: Float64,
    unloading: Float64,
    hardening: Float64,
    cap: Float64,
    softening: Float64,
    residual: Float64,
    mut limit: Float64,
    positive: Bool,
) -> Float64:
    var hardening_start = yield_force / unloading - (yield_force - residual) / hardening
    var cap_force = residual + (cap - hardening_start) * hardening
    var residual_start = cap + (residual - cap_force) / softening
    if strain < hardening_start if positive else strain > hardening_start:
        return residual
    if strain < cap if positive else strain > cap:
        return hardening * (strain - hardening_start) + residual
    if strain < residual_start if positive else strain > residual_start:
        var stress = cap_force + softening * (strain - cap)
        if stress < limit if positive else stress > limit:
            limit = stress
        return stress
    limit = residual
    return residual


def snap_bilinear_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref history = state.snap_bilinear[0]
    ref properties = definition.parameters.value()[]
    var modulus = properties[0]
    var positive_yield = properties[1]
    var negative_yield = properties[2]
    var hardening = properties[3] * modulus
    var softening = properties[4] * modulus
    var positive_cap = properties[5]
    var negative_cap = properties[6]
    var clamp_cap = Int(properties[7]) == 1
    var residual = properties[8]
    var positive_residual = residual * positive_yield
    var negative_residual = residual * negative_yield
    var trial = history.committed
    var increment = strain - trial.strain
    if (trial.stress + trial.unloading_stiffness * increment) * trial.stress <= 0.0:
        if history.damage.has(0):
            var factor = 1.0 - history.damage.response(0, 0)
            if factor < 0.0:
                factor = 0.0
            trial.positive_yield = factor * (positive_yield - positive_residual) + positive_residual
            trial.negative_yield = factor * (negative_yield - negative_residual) + negative_residual
        if history.damage.has(1):
            var factor = 1.0 - history.damage.response(1, 0)
            if factor < 0.0:
                factor = 0.0
            trial.unloading_stiffness = factor * (modulus - hardening) + hardening
        if history.damage.has(2):
            var reference_positive = (
                positive_yield
                + (positive_cap - positive_yield / modulus) * properties[3] * modulus
                - positive_residual
            ) / softening
            var reference_negative = (
                negative_yield
                + (negative_cap - negative_yield / modulus) * properties[3] * modulus
                - negative_residual
            ) / softening
            var factor_positive = 1.0 - history.damage.response(2, 1)
            if factor_positive < 0.0:
                factor_positive = 0.0
            var factor_negative = 1.0 - history.damage.response(2, -1)
            if factor_negative < 0.0:
                factor_negative = 0.0
            var adjusted_positive = (
                factor_positive * (positive_cap - reference_positive) + reference_positive
            )
            var adjusted_negative = (
                factor_negative * (negative_cap - reference_negative) + reference_negative
            )
            trial.positive_cap = (
                adjusted_positive if adjusted_positive > reference_positive else reference_positive
            )
            trial.negative_cap = (
                adjusted_negative if adjusted_negative < reference_negative else reference_negative
            )
    var stress = trial.stress + trial.unloading_stiffness * increment
    var upper = 0.0
    var lower = 0.0
    if stress >= 0.0:
        upper = _cap_envelope(
            strain,
            trial.positive_yield,
            trial.unloading_stiffness,
            hardening,
            trial.positive_cap,
            softening,
            positive_residual,
            trial.positive_limit,
            True,
        )
    else:
        lower = _cap_envelope(
            strain,
            trial.negative_yield,
            trial.unloading_stiffness,
            hardening,
            trial.negative_cap,
            softening,
            negative_residual,
            trial.negative_limit,
            False,
        )
    if stress > upper:
        stress = upper
    elif stress < lower:
        stress = lower
    if clamp_cap:
        if stress > trial.positive_limit:
            stress = trial.positive_limit
        elif stress < trial.negative_limit:
            stress = trial.negative_limit
    trial.tangent = (
        stress - trial.stress
    ) / increment if increment != 0.0 else trial.unloading_stiffness
    trial.strain = strain
    trial.stress = stress
    history.trial = trial
    state.eps_t = strain
    state.sig_t = stress
    state.tangent_t = trial.tangent
