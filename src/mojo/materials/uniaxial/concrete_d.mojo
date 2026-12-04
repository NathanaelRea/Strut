from std.math import pow
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


struct ConcreteDHistory(ImplicitlyCopyable, Movable):
    var compression_damage: Float64
    var tension_damage: Float64
    var compression_reduced: Float64
    var tension_reduced: Float64
    var plastic_strain: Float64
    var compression_limit: Float64
    var tension_limit: Float64
    var unloading: Bool

    def __init__(out self):
        self.compression_damage = 0.0
        self.tension_damage = 0.0
        self.compression_reduced = 0.0
        self.tension_reduced = 0.0
        self.plastic_strain = 0.0
        self.compression_limit = 0.0
        self.tension_limit = 0.0
        self.unloading = False


def _envelope_damage(
    strain: Float64,
    peak_strain: Float64,
    peak_stress: Float64,
    modulus: Float64,
    softening: Float64,
) -> Tuple[Float64, Float64]:
    var x = strain / peak_strain
    var ratio = peak_stress / (modulus * peak_strain)
    if x < 1.0:
        var exponent = 1.0 / (1.0 - ratio)
        var power = pow(x, exponent)
        var denominator = exponent + power - 1.0
        return (
            1.0 - ratio * exponent / (exponent - 1.0 + power),
            exponent
            * exponent
            * ratio
            * pow(x, exponent - 1.0)
            / (denominator * denominator)
            / peak_strain,
        )
    var delta = x - 1.0
    var denominator = softening * delta * delta + x
    return (
        1.0 - ratio / denominator,
        ratio * (softening * (2.0 * x - 2.0) + 1.0) / (denominator * denominator) / peak_strain,
    )


def concrete_d_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref history = state.concrete_d[1]
    history = state.concrete_d[0]
    state.eps_t = strain
    var increment = strain - state.eps_c
    if abs(increment) < 2.220446049250313e-16:
        state.sig_t = state.sig_c
        state.tangent_t = state.tangent_c
        return
    var extension = strain - history.plastic_strain
    var tension = extension > 0.0
    var on_envelope = (
        extension >= history.tension_limit if tension else strain <= history.compression_limit
    ) if history.unloading else (increment > 0.0 if tension else increment < 0.0)
    history.unloading = not on_envelope
    var modulus = definition.p4
    if not on_envelope:
        var damage = history.tension_reduced if tension else history.compression_reduced
        state.tangent_t = (1.0 - damage) * modulus
        state.sig_t = state.tangent_t * extension
        return
    if strain >= history.plastic_strain:
        history.tension_limit = extension
        var damage = _envelope_damage(
            extension, definition.p3, definition.p2, modulus, definition.p6
        )
        history.tension_damage = damage[0]
        history.tension_reduced = (
            history.tension_damage
            + history.compression_damage
            - history.tension_damage * history.compression_damage
        )
        state.sig_t = (1.0 - history.tension_reduced) * modulus * extension
        state.tangent_t = modulus * (
            1.0
            - history.tension_damage
            - damage[1] * (1.0 - history.compression_damage) * extension
        )
    else:
        history.compression_limit = strain
        var damage = _envelope_damage(strain, definition.p1, definition.p0, modulus, definition.p5)
        history.compression_damage = damage[0]
        history.tension_reduced = (
            history.tension_damage
            + history.compression_damage
            - history.tension_damage * history.compression_damage
        )
        var plastic_fraction = definition.p7 * (
            pow(2.718, history.compression_damage * definition.p8) - 1.0
        )
        history.plastic_strain = plastic_fraction * strain
        history.compression_reduced = (history.compression_damage - plastic_fraction) / (
            1.0 - plastic_fraction
        )
        state.sig_t = (
            (1.0 - history.compression_reduced) * modulus * (strain - history.plastic_strain)
        )
        state.tangent_t = modulus * (1.0 - history.compression_damage - damage[1] * strain)
