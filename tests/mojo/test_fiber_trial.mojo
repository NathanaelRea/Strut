from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)
from materials.uniaxial.catalogue import (
    lower_concrete04,
    lower_envelope_material,
    lower_parameterized_material,
    pack_hysteretic_values,
    steel4_default_values,
)
from sections.fiber_flat_history import (
    FlatFiberHistory,
    FlatFiberStrain,
    FlatFiberStress,
    FlatFiberTangent,
)
from sections.fiber2d import (
    FiberCell,
    _build_fiber_section2d_def,
    fiber_section2d_commit_from_offset,
    fiber_section2d_revert_trial_from_offset,
    fiber_section2d_runtime_alloc_instances,
    fiber_section2d_set_trial_from_offset,
)
from sections.fiber3d import (
    _build_fiber_section3d_def,
    fiber_history_parse_cache_size,
    fiber_history_should_defer,
    fiber_section3d_commit_from_offset,
    fiber_section3d_revert_trial_from_offset,
    fiber_section3d_runtime_alloc_instances,
    fiber_section3d_set_trial_instance,
    fiber_section3d_runtime_reserve_instances,
)
from sections.fiber_kernels import fiber_same_bits
from sections.thermal_profile2d import ThermalProfile2d
from solver.simd_contiguous import FLOAT64_SIMD_WIDTH
from std.testing import assert_equal, assert_false, assert_true
from tag_types import UniMaterialTypeTag


def main() raises:
    assert_equal(fiber_history_parse_cache_size("98304K\n"), 96 * 1024 * 1024)
    assert_equal(fiber_history_parse_cache_size("32M"), 32 * 1024 * 1024)
    assert_equal(fiber_history_parse_cache_size(""), 32 * 1024 * 1024)
    assert_equal(fiber_history_parse_cache_size("badK"), 32 * 1024 * 1024)
    assert_false(fiber_history_should_defer(64 * 1024 * 1024 - 1, 96 * 1024 * 1024))
    assert_true(fiber_history_should_defer(64 * 1024 * 1024, 96 * 1024 * 1024))
    assert_false(fiber_history_should_defer(2, 4))
    assert_true(fiber_history_should_defer(3, 4))
    var states: List[UniMaterialState] = []
    var concrete = UniMaterialDef(
        UniMaterialTypeTag.Concrete02,
        -5.0,
        -0.002,
        -1.0,
        -0.006,
        0.1,
        0.5,
        280.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    var materials: List[UniMaterialDef] = [concrete]
    var fibers: List[FiberCell] = [
        FiberCell(-1.0, -1.0, 1.0, 0),
        FiberCell(1.0, -1.0, 1.0, 0),
        FiberCell(-1.0, 1.0, 1.0, 0),
        FiberCell(1.0, 1.0, 1.0, 0),
    ]
    var sec2 = _build_fiber_section2d_def(0, 4, 0.0, fibers, materials)
    var sec3 = _build_fiber_section3d_def(0, 4, 0.0, 0.0, fibers, materials)
    var offset2 = fiber_section2d_runtime_alloc_instances(sec2, 2)
    var offset3 = fiber_section3d_runtime_alloc_instances(sec3, 2)

    var before2 = fiber_section2d_set_trial_from_offset(sec2, states, offset2, 4, -0.001, 0.0)
    var before3 = fiber_section3d_set_trial_instance(sec3, 0, -0.001, 0.0, 0.0)
    assert_true(sec2.trial_response[0].matches(SIMD[DType.float64, 2](-0.001, 0.0)))
    assert_false(sec2.trial_response[0].matches(SIMD[DType.float64, 2](-0.001, -0.0)))
    assert_true(sec3.trial_response[0].matches(SIMD[DType.float64, 4](-0.001, 0.0, 0.0, 0.0)))
    assert_false(sec3.trial_response[0].matches(SIMD[DType.float64, 4](-0.001, -0.0, 0.0, 0.0)))
    assert_false(sec2.trial_response[1].valid)
    assert_false(sec3.trial_response[1].valid)
    var repeat2 = fiber_section2d_set_trial_from_offset(sec2, states, offset2, 4, -0.001, 0.0)
    var repeat3 = fiber_section3d_set_trial_instance(sec3, 0, -0.001, 0.0, 0.0)
    assert_equal(before2.axial_force, repeat2.axial_force)
    assert_equal(before3.axial_force, repeat3.axial_force)

    fiber_section2d_revert_trial_from_offset(sec2, states, offset2, 4)
    fiber_section3d_revert_trial_from_offset(sec3, states, offset3, 4)
    assert_false(sec2.trial_response[0].valid)
    assert_false(sec3.trial_response[0].valid)
    var retest2 = fiber_section2d_set_trial_from_offset(sec2, states, offset2, 4, -0.001, 0.0)
    var retest3 = fiber_section3d_set_trial_instance(sec3, 0, -0.001, 0.0, 0.0)
    assert_equal(before2.k11, retest2.k11)
    assert_equal(before3.k11, retest3.k11)

    fiber_section2d_commit_from_offset(sec2, states, offset2, 4)
    fiber_section3d_commit_from_offset(sec3, states, offset3, 4)
    assert_false(sec2.trial_response[0].valid)
    assert_false(sec3.trial_response[0].valid)
    var unload2 = fiber_section2d_set_trial_from_offset(sec2, states, offset2, 4, -0.0005, 0.0)
    var unload3 = fiber_section3d_set_trial_instance(sec3, 0, -0.0005, 0.0, 0.0)
    assert_true(unload2.axial_force > before2.axial_force)
    assert_true(unload3.axial_force > before3.axial_force)

    # A reverted trial must leave committed fiber strains at the
    # displacement and curvatures from the preceding commit.
    var bent = fiber_section3d_set_trial_instance(sec3, 1, -0.001, 0.0003, -0.00025)
    fiber_section3d_commit_from_offset(sec3, states, offset3 + 4, 4)
    _ = fiber_section3d_set_trial_instance(sec3, 1, 0.0002, 0.0, 0.0)
    fiber_section3d_revert_trial_from_offset(sec3, states, offset3 + 4, 4)
    var restored = fiber_section3d_set_trial_instance(sec3, 1, -0.001, 0.0003, -0.00025)
    assert_true(fiber_same_bits(bent.axial_force, restored.axial_force))
    assert_true(fiber_same_bits(bent.moment_y, restored.moment_y))
    assert_true(fiber_same_bits(bent.moment_z, restored.moment_z))
    assert_true(fiber_same_bits(bent.k11, restored.k11))
    assert_true(fiber_same_bits(bent.k23, restored.k23))

    _test_thermal_deferred_history(UniMaterialTypeTag.Steel02)
    _test_thermal_deferred_history(UniMaterialTypeTag.Concrete01)
    _test_flat_concrete04_history()
    _test_flat_steel_histories[False, False]()
    _test_flat_steel_histories[True, False]()
    _test_flat_steel_histories[True, True]()


def _test_thermal_deferred_history(material_type: Int) raises:
    var material = UniMaterialDef(
        material_type, -5.0, -0.002, -1.0, -0.006, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    )
    if material_type == UniMaterialTypeTag.Steel02:
        material = UniMaterialDef(
            material_type, 66.8, 29000.0, 0.01, 18.0, 0.925, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0
        )
    var materials: List[UniMaterialDef] = [material]
    var fibers: List[FiberCell] = [FiberCell(-1.0, -1.0, 1.0, 0), FiberCell(1.0, 1.0, 1.0, 0)]
    var banked = _build_fiber_section3d_def(0, 2, 0.0, 0.0, fibers, materials)
    var deferred = _build_fiber_section3d_def(0, 2, 0.0, 0.0, fibers, materials)
    fiber_section3d_runtime_reserve_instances(deferred, 1, True)
    var banked_offset = fiber_section3d_runtime_alloc_instances(banked, 1)
    var deferred_offset = fiber_section3d_runtime_alloc_instances(deferred, 1)
    assert_true(deferred.runtime_defer_s2_c1)
    var thermal = ThermalProfile2d()
    thermal.count = 2
    thermal.locations[0] = -2.0
    thermal.locations[1] = 2.0
    thermal.temperatures[0] = 100.0
    thermal.temperatures[1] = 200.0
    var states: List[UniMaterialState] = []
    var strains: List[Float64] = [-0.004, -0.001, 0.004, 0.001, -0.005]
    for strain in strains:
        var expected = fiber_section3d_set_trial_instance(
            banked, 0, strain, 0.0001, -0.0002, thermal
        )
        var actual = fiber_section3d_set_trial_instance(
            deferred, 0, strain, 0.0001, -0.0002, thermal
        )
        assert_true(
            fiber_same_bits(expected.axial_force, actual.axial_force),
            "thermal axial force differs between history layouts",
        )
        assert_true(fiber_same_bits(expected.moment_y, actual.moment_y))
        assert_true(fiber_same_bits(expected.moment_z, actual.moment_z))
        assert_true(fiber_same_bits(expected.k11, actual.k11))
        assert_true(fiber_same_bits(expected.k12, actual.k12))
        assert_true(fiber_same_bits(expected.k13, actual.k13))
        assert_true(fiber_same_bits(expected.k22, actual.k22))
        assert_true(fiber_same_bits(expected.k23, actual.k23))
        assert_true(fiber_same_bits(expected.k33, actual.k33))
        fiber_section3d_commit_from_offset(banked, states, banked_offset, 2)
        fiber_section3d_commit_from_offset(deferred, states, deferred_offset, 2)


def _test_flat_concrete04_history() raises:
    var material = lower_concrete04(-5.0, -0.002, -0.006, 4200.0, 0.6, 0.002, 0.1)
    var compression_only = lower_concrete04(-4.0, -0.0025, -0.008, 3600.0, 0.0, 0.0, 0.0)
    var banked = FlatFiberHistory()
    var count = 2 * FLOAT64_SIMD_WIDTH + 3
    var states: List[UniMaterialState] = []
    for i in range(count):
        var definition = compression_only if i % 2 else material
        assert_equal(banked.add(i % 2, definition, Float64(i - count // 2), 0.0), i)
        states.append(UniMaterialState(definition))
    banked.finish_definition()
    assert_equal(banked.banked_bytes(), count * 128)
    var deferred = banked
    deferred.reserve(2, True)
    banked.allocate(0, 2)
    deferred.allocate(0, 1)
    deferred.allocate(1, 1)
    assert_true(deferred.deferred)
    assert_false(banked.deferred)
    var strains: List[Float64] = [
        -0.003,
        -0.001,
        0.0006,
        0.0003,
        0.0003,
        0.003,
        -0.004,
        -0.009,
        -0.0001,
    ]
    for strain in strains:
        var curvature = 0.0001
        var deformation = SIMD[DType.float64, 4](strain, 0.0, curvature, 0.0)
        var banked_response = banked.evaluate[False](1, deformation)
        var discarded = SIMD[DType.float64, 4](0.002, 0.0, 0.0, 0.0)
        _ = deferred.evaluate[True](1, discarded)
        var deferred_response = deferred.evaluate[True](1, deformation)
        for i in range(count):
            var definition = compression_only if i % 2 else material
            uniaxial_set_trial_strain(
                definition, states[i], strain - Float64(i - count // 2) * curvature
            )
            assert_true(fiber_same_bits(banked_response[i][0], states[i].sig_t))
            assert_true(fiber_same_bits(banked_response[i][1], states[i].tangent_t))
            assert_true(fiber_same_bits(deferred_response[i][0], states[i].sig_t))
            assert_true(fiber_same_bits(deferred_response[i][1], states[i].tangent_t))
            uniaxial_commit(states[i])
        deferred.rebuild_at_commit(1, deformation)
        banked.finish_trial[True](1, 2)
        _ = banked.evaluate[False](1, discarded)
        banked.finish_trial[False](1, 2)
        for i in range(count):
            assert_true(
                fiber_same_bits(deferred.committed_value(1, i, FlatFiberStrain), states[i].eps_c)
            )
            assert_true(
                fiber_same_bits(deferred.committed_value(1, i, FlatFiberStress), states[i].sig_c)
            )
            assert_true(
                fiber_same_bits(
                    deferred.committed_value(1, i, FlatFiberTangent), states[i].tangent_c
                )
            )
            assert_true(
                fiber_same_bits(banked.banked_trial_value(1, i, FlatFiberStrain), states[i].eps_c)
            )
            assert_true(
                fiber_same_bits(banked.banked_trial_value(1, i, FlatFiberStress), states[i].sig_c)
            )
            assert_true(
                fiber_same_bits(
                    banked.banked_trial_value(1, i, FlatFiberTangent), states[i].tangent_c
                )
            )
            assert_true(fiber_same_bits(banked.committed_value(0, i, FlatFiberStress), 0.0))
            assert_true(fiber_same_bits(deferred.committed_value(0, i, FlatFiberStress), 0.0))


def _test_flat_steel_histories[is_3d: Bool, defer: Bool]() raises:
    var mpf = UniMaterialDef(
        UniMaterialTypeTag.SteelMPF,
        66.8,
        68.0,
        29000.0,
        0.01,
        0.012,
        18.0,
        0.925,
        0.15,
        0.02,
        1.0,
        0.03,
        1.0,
    )
    var hysteretic = lower_envelope_material[UniMaterialTypeTag.Hysteretic](
        pack_hysteretic_values(
            "Hysteretic",
            [
                66.8,
                0.0023,
                80.0,
                0.05,
                -66.8,
                -0.0023,
                -80.0,
                -0.05,
                0.35,
                0.6,
                0.02,
                0.01,
                0.25,
            ],
        )
    )
    var steel_values: List[Float64] = [
        66.8,
        29000.0,
        0.01,
        18.0,
        0.925,
        0.15,
        0.012,
        17.0,
        0.91,
        0.2,
        0.02,
        1.0,
        0.003,
        4.0,
        0.5,
        0.018,
        1.05,
        0.004,
        4.5,
        95.0,
        7.0,
        90.0,
        8.0,
        1.0,
        2.0,
    ]
    var steel = lower_parameterized_material[UniMaterialTypeTag.Steel4](steel_values^)
    var no_memory_values = steel4_default_values(66.8, 29000.0)
    no_memory_values[23] = 0.0
    var no_memory = lower_parameterized_material[UniMaterialTypeTag.Steel4](no_memory_values^)
    var definitions: List[UniMaterialDef] = [mpf, hysteretic, steel, mpf, no_memory]
    var states: List[UniMaterialState] = []
    var history = FlatFiberHistory()
    for i in range(len(definitions)):
        var definition_index = 0 if i == 3 else i
        assert_equal(history.add(definition_index, definitions[i], Float64(i), Float64(-i)), i)
        states.append(UniMaterialState(definitions[i]))
    history.finish_definition()
    assert_equal(history.banked_bytes(), 2 * 464 + 144 + 400 + 304)
    history.reserve(2, defer)
    history.allocate(0, 1)
    history.allocate(1, 1)
    assert_equal(history.deferred, defer)
    assert_false(history.rebuildable)

    # Descending excursions exercise parent memory growth. Repeating a trial
    # at the committed strain after an excursion exercises Hysteretic's early return.
    var strains: List[Float64] = [
        0.0,
        0.03,
        -0.028,
        0.026,
        -0.024,
        0.023,
        -0.022,
        0.021,
        -0.020,
        0.039,
        -0.042,
        0.0,
    ]
    var previous = 0.0
    for strain in strains:
        _compare_flat_steel_trial[is_3d](history, definitions, states, strain)
        _compare_flat_steel_trial[is_3d](history, definitions, states, strain)
        _compare_flat_steel_trial[is_3d](history, definitions, states, previous)
        _compare_flat_steel_trial[is_3d](history, definitions, states, strain)
        var deformation = SIMD[DType.float64, 4](strain, 0.0, 0.0, 0.0)
        comptime if defer:
            history.rebuild_at_commit(1, deformation)
        history.finish_trial[True](1, 2)
        for i in range(len(states)):
            uniaxial_commit(states[i])
            assert_true(
                fiber_same_bits(history.committed_value(1, i, FlatFiberStrain), states[i].eps_c)
            )
            assert_true(
                fiber_same_bits(history.committed_value(1, i, FlatFiberStress), states[i].sig_c)
            )
            assert_true(
                fiber_same_bits(
                    history.committed_value(1, i, FlatFiberTangent), states[i].tangent_c
                )
            )
        _compare_flat_steel_trial[is_3d](history, definitions, states, strain + 0.005)
        history.finish_trial[False](1, 2)
        for i in range(len(states)):
            uniaxial_revert_trial(states[i])
            comptime if not defer:
                assert_true(
                    fiber_same_bits(
                        history.banked_trial_value(1, i, FlatFiberStrain), states[i].eps_t
                    )
                )
                assert_true(
                    fiber_same_bits(
                        history.banked_trial_value(1, i, FlatFiberStress), states[i].sig_t
                    )
                )
                assert_true(
                    fiber_same_bits(
                        history.banked_trial_value(1, i, FlatFiberTangent), states[i].tangent_t
                    )
                )
        _compare_flat_steel_trial[is_3d](history, definitions, states, strain)
        previous = strain
    assert_true(len(states[2].steel4[0].parents.curves) > 1)
    assert_equal(len(states[4].steel4[0].parents.curves), 0)


def _compare_flat_steel_trial[
    is_3d: Bool
](
    mut history: FlatFiberHistory,
    definitions: List[UniMaterialDef],
    mut states: List[UniMaterialState],
    strain: Float64,
) raises:
    var responses = history.evaluate[is_3d](1, SIMD[DType.float64, 4](strain, 0.0, 0.0, 0.0))
    for i in range(len(states)):
        uniaxial_set_trial_strain(definitions[i], states[i], strain)
        assert_true(fiber_same_bits(responses[i][0], states[i].sig_t))
        assert_true(fiber_same_bits(responses[i][1], states[i].tangent_t))
