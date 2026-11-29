from std.math import exp

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from simd_math import pow_nonneg


comptime _epsilon = 2.220446049250313e-16


def concrete06_initial_tangent(definition: UniMaterialDefinition) -> Float64:
    return definition.p0 / definition.p1 * definition.p2 / (definition.p2 - 1.0)


def _compression_strength(
    definition: UniMaterialDefinition, strain: Float64
) -> Tuple[Float64, Float64]:
    var shape = definition.p2
    var exponent = shape if strain > definition.p1 else definition.p3 * shape
    var ratio = strain / definition.p1
    var x = pow_nonneg(ratio, exponent)
    var denominator = shape - 1.0 + x
    var stress = definition.p0 * (shape * ratio / denominator)
    var tangent = (
        definition.p0
        / definition.p1
        * (shape / denominator - exponent * shape * x / (denominator * denominator))
    )
    return (stress, tangent)


def _tensile_strength(
    definition: UniMaterialDefinition, strain: Float64
) -> Tuple[Float64, Float64]:
    if strain + _epsilon >= definition.p6:
        var scaled_strength = pow_nonneg(definition.p6 / strain, definition.p7)
        return (
            definition.p5 * scaled_strength,
            -definition.p5 * scaled_strength * definition.p7 / strain,
        )
    var stiffness = definition.p5 / definition.p6
    return (stiffness * strain, stiffness)


struct Concrete06History(ImplicitlyCopyable, Movable):
    var min_strain: Float64
    var min_stress: Float64
    var tension_peak_stress: Float64
    var offset: Float64
    var offset_after_compression: Float64
    var offset_after_tension: Float64
    var accumulated_offset: Float64
    var unload_after_compression: Float64
    var unload_after_tension: Float64
    var tensile_stiffness: Float64

    def __init__(out self, definition: UniMaterialDefinition):
        self.min_strain = -1.0e-8
        self.min_stress = _compression_strength(definition, self.min_strain)[0]
        self.tension_peak_stress = definition.p5
        self.offset = 0.0
        self.offset_after_compression = 0.0
        self.offset_after_tension = 0.0
        self.accumulated_offset = 0.0
        self.unload_after_compression = concrete06_initial_tangent(definition)
        self.unload_after_tension = self.unload_after_compression
        self.tensile_stiffness = definition.p5 / definition.p6


def concrete06_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    state.concrete06[1] = state.concrete06[0]
    ref trial = state.concrete06[1]
    var compression_stiffness = concrete06_initial_tangent(definition)
    state.eps_t = strain
    if strain - _epsilon <= trial.min_strain:
        trial.min_strain = strain
        var response = _compression_strength(definition, strain)
        state.sig_t = response[0]
        state.tangent_t = response[1]
        trial.min_stress = state.sig_t
        trial.offset_after_compression = max(
            (1.0 - exp(-strain / definition.p1 * definition.p4)) * strain,
            strain - state.sig_t / compression_stiffness,
        )
        trial.unload_after_compression = min(
            state.sig_t / (strain - trial.offset_after_compression), compression_stiffness
        )
        trial.offset = trial.offset_after_compression
        return

    var after_tension = abs(trial.offset - trial.offset_after_tension) <= _epsilon
    if strain - _epsilon >= trial.min_strain and strain + _epsilon <= trial.offset:
        var reload = trial.unload_after_tension if after_tension else trial.unload_after_compression
        var upper_stress = trial.min_stress + reload * (strain - trial.min_strain)
        var lower_stiffness = min(reload, 0.071 * compression_stiffness)
        var lower_stress = lower_stiffness * (strain - trial.offset)
        var predicted_stress = state.sig_c + compression_stiffness * (strain - state.eps_c)
        if upper_stress - _epsilon <= predicted_stress <= lower_stress + _epsilon:
            state.sig_t = predicted_stress
            state.tangent_t = compression_stiffness
        elif lower_stress - _epsilon <= predicted_stress:
            state.sig_t = lower_stress
            state.tangent_t = lower_stiffness
        else:
            state.sig_t = upper_stress
            state.tangent_t = reload
    elif (strain - trial.offset) + _epsilon <= trial.tension_peak_stress / trial.tensile_stiffness:
        state.sig_t = trial.tensile_stiffness * (strain - trial.offset)
        state.tangent_t = trial.tensile_stiffness
    else:
        var previous_offset = (
            trial.offset_after_tension if after_tension else trial.offset_after_compression
        )
        var response = _tensile_strength(
            definition, strain - previous_offset + trial.accumulated_offset
        )
        state.sig_t = response[0]
        state.tangent_t = response[1]
        trial.tension_peak_stress = state.sig_t
        var initial_tension = definition.p5 / definition.p6
        trial.offset_after_tension = min(
            (1.0 - exp(-strain / definition.p6 * definition.p8)) * strain,
            strain - state.sig_t / initial_tension,
        )
        trial.tensile_stiffness = min(
            state.sig_t / (strain - trial.offset_after_tension), initial_tension
        )
        var offset_at_start = trial.offset if after_tension else trial.offset_after_compression
        trial.accumulated_offset = (
            trial.offset_after_tension - offset_at_start + trial.accumulated_offset
        )
        trial.unload_after_tension = trial.min_stress / (
            trial.min_strain - trial.offset_after_tension
        )
        trial.offset = trial.offset_after_tension
