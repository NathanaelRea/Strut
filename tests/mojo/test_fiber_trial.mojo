from materials import UniMaterialDef, UniMaterialState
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
