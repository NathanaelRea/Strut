from std.math import log
from std.memory import Pointer

from materials.uniaxial.core import UniMaterialDef, UniMaterialDefinition, UniMaterialPointState
from simd_math import simd_pow_nonneg


@fieldwise_init
struct _Concrete04History[lanes: Int](ImplicitlyCopyable, Movable):
    comptime Value = SIMD[DType.float64, Self.lanes]
    var min_strain: Self.Value
    var max_strain: Self.Value
    var compressive_offset: Self.Value
    var compressive_unload: Self.Value
    var tensile_unload: Self.Value

    def __init__(out self, stiffness: Float64, tension_enabled: Bool):
        self = Self(
            Self.Value(0.0),
            Self.Value(0.0),
            Self.Value(0.0),
            Self.Value(stiffness),
            Self.Value(stiffness if tension_enabled else 0.0),
        )


comptime Concrete04History = _Concrete04History[1]


@always_inline
def _concrete04_trial[
    lanes: Int
](
    definition: UniMaterialDefinition,
    strain: SIMD[DType.float64, lanes],
    mut history: _Concrete04History[lanes],
    mut trial_strain: SIMD[DType.float64, lanes],
    mut stress: SIMD[DType.float64, lanes],
    mut tangent: SIMD[DType.float64, lanes],
):
    # All arithmetic within a lane follows the scalar Concrete04 expressions.
    # Masks keep the committed values in lanes whose trial does not update them.
    comptime Value = SIMD[DType.float64, lanes]
    var zero = Value(0.0)
    var positive = strain.gt(zero)
    var no_tension = positive & SIMD[DType.bool, lanes](fill=definition.p4 == 0.0)
    var increment = strain - trial_strain
    var active = ~(no_tension | abs(increment).lt(Value(2.220446049250313e-16)))
    trial_strain = (active | no_tension).select(strain, trial_strain)

    var tension = active & (positive | (strain.eq(zero) & increment.gt(zero)))
    var tensile_reload = tension & ~(increment.le(zero) | strain.lt(history.max_strain))
    var tensile_unload = tension & ~tensile_reload
    tangent = tensile_unload.select(history.tensile_unload, tangent)
    stress = tensile_unload.select(strain * history.tensile_unload, stress)
    if tensile_reload.reduce_or():
        var stiffness = Value(definition.p3)
        var cracking_strain = Value(definition.p4 / definition.p3)
        var elastic = strain.le(cracking_strain)
        var softening = ~(elastic | strain.gt(Value(definition.p5)))
        var tensile_stress = elastic.select(strain * stiffness, zero)
        var tensile_tangent = elastic.select(stiffness, zero)
        if (tensile_reload & softening).reduce_or():
            var span = Value(definition.p5) - cracking_strain
            var envelope = Value(definition.p4) * simd_pow_nonneg[lanes](
                Value(definition.p6), (strain - cracking_strain) / span
            )
            tensile_stress = softening.select(envelope, tensile_stress)
            tensile_tangent = softening.select(
                envelope * Value(log(definition.p6)) / span, tensile_tangent
            )
        history.max_strain = tensile_reload.select(strain, history.max_strain)
        stress = tensile_reload.select(tensile_stress, stress)
        tangent = tensile_reload.select(tensile_tangent, tangent)
        history.tensile_unload = tensile_reload.select(stress / strain, history.tensile_unload)

    var compression = active & ~tension
    var compressive_reload = compression & increment.le(zero) & strain.le(history.min_strain)
    if compressive_reload.reduce_or():
        var fc = Value(definition.p0)
        var peak = Value(definition.p1)
        var ultimate = Value(definition.p2)
        var stiffness = Value(definition.p3)
        var on_envelope = ~strain.lt(ultimate)
        var envelope_stress = zero
        var envelope_tangent = zero
        if (compressive_reload & on_envelope).reduce_or():
            var secant = definition.p0 / definition.p1
            var exponent = Value(
                400.0 if secant >= definition.p3 else definition.p3 / (definition.p3 - secant)
            )
            var ratio = strain / peak
            var power = simd_pow_nonneg[lanes](ratio, exponent)
            var denominator = exponent - Value(1.0) + power
            envelope_stress = on_envelope.select(fc * ratio * exponent / denominator, zero)
            envelope_tangent = on_envelope.select(
                fc
                * exponent
                * (exponent - Value(1.0))
                * (Value(1.0) - power)
                / (denominator * denominator * peak),
                zero,
            )
        history.min_strain = compressive_reload.select(strain, history.min_strain)
        stress = compressive_reload.select(envelope_stress, stress)
        tangent = compressive_reload.select(envelope_tangent, tangent)

        var ratio = max(strain, ultimate) / peak
        var unload_ratio = ratio.lt(Value(2.0)).select(
            Value(0.145) * ratio * ratio + Value(0.13) * ratio,
            Value(0.707) * (ratio - Value(2.0)) + Value(0.834),
        )
        var offset = unload_ratio * peak
        var span = strain - offset
        var elastic_span = stress / stiffness
        var keep_offset = span.gt(Value(-2.220446049250313e-16))
        var secant_unload = ~keep_offset & span.le(elastic_span)
        offset = keep_offset.select(offset, strain - secant_unload.select(span, elastic_span))
        history.compressive_offset = compressive_reload.select(offset, history.compressive_offset)
        history.compressive_unload = compressive_reload.select(
            secant_unload.select(stress / span, stiffness), history.compressive_unload
        )

    var other_compression = compression & ~compressive_reload
    var unload = strain.lt(history.compressive_offset) | (
        increment.gt(zero) & strain.eq(history.compressive_offset)
    )
    var unload_stress = history.compressive_unload * (strain - history.compressive_offset)
    stress = other_compression.select(unload.select(unload_stress, zero), stress)
    tangent = other_compression.select(unload.select(history.compressive_unload, zero), tangent)
    stress = no_tension.select(zero, stress)
    tangent = no_tension.select(zero, tangent)
    history.tensile_unload = no_tension.select(zero, history.tensile_unload)


def concrete04_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    state.concrete04[1] = state.concrete04[0]
    state.eps_t = state.eps_c
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c
    _concrete04_trial[1](
        definition, strain, state.concrete04[1], state.eps_t, state.sig_t, state.tangent_t
    )


# Slots 0–2 hold strain, stress and tangent. Slots 3–7 follow Concrete04History.
struct Concrete04Flat:
    comptime WIDTH = 8
    comptime REBUILDABLE = True

    @staticmethod
    def initialize(
        definition: UniMaterialDef, record: Pointer[Float64, MutUntrackedOrigin], stride: Int
    ):
        var history = Concrete04History(definition.p3, definition.p4 > 0.0)
        record[unsafe_offset=0] = 0.0
        record[unsafe_offset=stride] = 0.0
        record[unsafe_offset=2 * stride] = definition.p3
        record[unsafe_offset=3 * stride] = history.min_strain
        record[unsafe_offset=4 * stride] = history.max_strain
        record[unsafe_offset=5 * stride] = history.compressive_offset
        record[unsafe_offset=6 * stride] = history.compressive_unload
        record[unsafe_offset=7 * stride] = history.tensile_unload

    @staticmethod
    @always_inline
    def trial[
        lanes: Int
    ](
        definition: UniMaterialDef,
        committed: Pointer[Float64, MutUntrackedOrigin],
        strain: SIMD[DType.float64, lanes],
        target: Pointer[Float64, MutUntrackedOrigin],
        stride: Int,
        store_history: Bool,
    ) -> Tuple[SIMD[DType.float64, lanes], SIMD[DType.float64, lanes]]:
        var trial_strain = committed.unsafe_load[width=lanes, alignment=1](0)
        var stress = committed.unsafe_load[width=lanes, alignment=1](stride)
        var tangent = committed.unsafe_load[width=lanes, alignment=1](2 * stride)
        var history = _Concrete04History[lanes](
            committed.unsafe_load[width=lanes, alignment=1](3 * stride),
            committed.unsafe_load[width=lanes, alignment=1](4 * stride),
            committed.unsafe_load[width=lanes, alignment=1](5 * stride),
            committed.unsafe_load[width=lanes, alignment=1](6 * stride),
            committed.unsafe_load[width=lanes, alignment=1](7 * stride),
        )
        _concrete04_trial[lanes](definition, strain, history, trial_strain, stress, tangent)
        if store_history:
            target.unsafe_store[width=lanes, alignment=1](0, trial_strain)
            target.unsafe_store[width=lanes, alignment=1](stride, stress)
            target.unsafe_store[width=lanes, alignment=1](2 * stride, tangent)
            target.unsafe_store[width=lanes, alignment=1](3 * stride, history.min_strain)
            target.unsafe_store[width=lanes, alignment=1](4 * stride, history.max_strain)
            target.unsafe_store[width=lanes, alignment=1](5 * stride, history.compressive_offset)
            target.unsafe_store[width=lanes, alignment=1](6 * stride, history.compressive_unload)
            target.unsafe_store[width=lanes, alignment=1](7 * stride, history.tensile_unload)
        return (stress, tangent)
