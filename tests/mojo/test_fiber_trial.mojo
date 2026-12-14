from elements.force_beam_column2d import (
    ForceBeamColumn2dScratch,
    _force_beam_column2d_corotational_basic_to_global,
    force_beam_column2d_basic_displacement,
    force_beam_column2d_fiber_state_count,
    force_beam_column2d_global_tangent_and_internal,
)
from solver.profile import RuntimeProfileMetrics
from solver.run_case.input_types import ElementLoadInput
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)
from materials.uniaxial.min_max import StrainLimits
from materials.uniaxial.multilinear import StressStrainPoint
from sections.fiber_compact_history import CompactKind, FiberFallbackPoints, FiberPointResponse
from materials.uniaxial.catalogue import (
    lower_concrete,
    lower_concrete04,
    lower_elastic_pp,
    lower_elastic_pp_gap,
    lower_envelope_material,
    lower_hardening,
    lower_multilinear,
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
    _fiber_section2d_runtime_apply_steel01,
    _ordered_section_flexibility,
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
from sections.fiber_kernels import _concrete02_tens_envlp_simd, fiber_same_bits
from sections.thermal_profile2d import ThermalProfile2d
from solver.simd_contiguous import FLOAT64_SIMD_WIDTH
from std.testing import assert_equal, assert_false, assert_true
from tag_types import UniMaterialTypeTag


def main() raises:
    # DGETRF/DGETRI in the pinned OpenBLAS. The pivoted block's two
    # coupling terms differ by one ulp despite a symmetric tangent.
    var pivoted = _ordered_section_flexibility(2.0, 7.0, 5.0)
    assert_true(pivoted[0])
    assert_equal(pivoted[1], -0.1282051282051282)
    assert_equal(pivoted[2], 0.17948717948717946)
    assert_equal(pivoted[3], 0.1794871794871795)
    assert_equal(pivoted[4], -0.05128205128205128)
    var regular = _ordered_section_flexibility(11.0, 3.0, 8.0)
    assert_true(regular[0])
    assert_equal(regular[1], 0.10126582278481013)
    assert_equal(regular[4], 0.13924050632911392)
    assert_false(_ordered_section_flexibility(0.0, 0.0, 1.0)[0])
    assert_false(_ordered_section_flexibility(2.0, 4.0, 8.0)[0])

    _test_concrete02_without_tension()
    _test_source_ordered_steel01()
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
    _test_compact_minmax_failure_and_revert(concrete)
    _test_compact_fallback_kinds()
    _test_compact_section_caching()
    _test_force_beam_compatibility_retry()
    _test_force_beam_uses_accepted_section_response()
    _test_force_beam_corotational_transform()


def _check_compact_trial(point: FiberPointResponse, generic: UniMaterialState) raises:
    assert_true(fiber_same_bits(point.strain, generic.eps_t))
    assert_true(fiber_same_bits(point.stress, generic.sig_t))
    assert_true(fiber_same_bits(point.tangent, generic.tangent_t))


def _test_compact_minmax_failure_and_revert(var definition: UniMaterialDef) raises:
    definition.strain_limits = StrainLimits(-0.004, 0.004)
    var generic = UniMaterialState(definition)
    var compact = FiberFallbackPoints()
    compact.add_site(definition, True, 0)
    assert_equal(compact.uniform_kind(), CompactKind.LimitedConcrete02)
    assert_true(compact.cacheable_trial())
    compact.allocate(1)
    var initial = uni_mat_initial_tangent(definition)
    var strains: List[Float64] = [-0.002, 0.001, -0.004, -0.002, 0.004, 0.0]
    for i in range(len(strains)):
        var strain = strains[i]
        uniaxial_set_trial_strain(definition, generic, strain)
        var pair = compact.set_compact_trial[CompactKind.LimitedConcrete02](0, 0, strain)
        assert_true(fiber_same_bits(pair[0], generic.sig_t))
        assert_true(fiber_same_bits(pair[1], generic.tangent_t))
        if i == 2:
            uniaxial_revert_trial(generic)
            compact.finish_range[False](0, 1)
        elif i == 0 or i == 4:
            uniaxial_commit(generic)
            compact.finish_range[True](0, 1)
        _check_compact_trial(compact.response(0, 0, False, initial), generic)
        assert_equal(compact.failure(0, 0), 1.0 if i >= 4 else 0.0)
        var committed = compact.response(0, 0, True, initial, mask_failure=True)
        assert_true(fiber_same_bits(committed.strain, generic.eps_c))
        assert_true(fiber_same_bits(committed.stress, 0.0 if i >= 4 else generic.sig_c))
        assert_true(
            fiber_same_bits(committed.tangent, 1.0e-8 * initial if i >= 4 else generic.tangent_c)
        )


def _test_compact_fallback_kinds() raises:
    var epp = lower_elastic_pp(29000.0, 0.002, -0.0025, 0.0005)
    var eml_points: List[StressStrainPoint] = [
        StressStrainPoint(-0.01, -30.0),
        StressStrainPoint(-0.002, -10.0),
        StressStrainPoint(0.0, 0.0),
        StressStrainPoint(0.002, 12.0),
        StressStrainPoint(0.01, 24.0),
    ]
    var eml = lower_multilinear("ElasticMultiLinear", eml_points^, 0.0)
    var gap_nodam = lower_elastic_pp_gap[False](29000.0, 60.0, 0.001, 0.05, False)
    var gap_dam = lower_elastic_pp_gap[False](29000.0, -60.0, -0.001, 0.05, True)
    var hard = lower_hardening(29000.0, 60.0, 1000.0, 500.0, 0.0)
    var lim_c2 = UniMaterialDef(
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
    lim_c2.strain_limits = StrainLimits(-0.005, 0.005)
    var c4 = lower_concrete04(-5.0, -0.002, -0.006, 4200.0, 0.6, 0.002, 0.1)
    var hys = lower_envelope_material[UniMaterialTypeTag.Hysteretic](
        pack_hysteretic_values(
            "Hysteretic",
            [
                60.0,
                0.002,
                75.0,
                0.04,
                -60.0,
                -0.002,
                -75.0,
                -0.04,
                0.4,
                0.5,
                0.02,
                0.01,
                0.2,
            ],
        )
    )
    var generic_mat = lower_hardening(29000.0, 60.0, 1000.0, 500.0, 0.1)
    # MinMax around a non-Concrete02 material keeps the generic point layout.
    generic_mat.strain_limits = StrainLimits(-1.0, 1.0)
    var defs: List[UniMaterialDef] = [
        epp,
        eml,
        gap_nodam,
        gap_dam,
        hard,
        lim_c2,
        c4,
        hys,
        generic_mat,
    ]
    var mixed = FiberFallbackPoints()
    var states: List[UniMaterialState] = []
    for i in range(len(defs)):
        mixed.add_site(defs[i], True, i)
        states.append(UniMaterialState(defs[i]))
    assert_equal(mixed.uniform_kind(), CompactKind.Mixed)
    assert_false(mixed.cacheable_trial())
    mixed.allocate(2)
    assert_equal(len(mixed.generic), 2)
    var thermal = ThermalProfile2d()
    # Include exact ElasticMultiLinear knot repeat after descent (-0.002) and
    # large excursions to trigger yielding, gap closure, and MinMax failure.
    var strains: List[Float64] = [
        0.0,
        0.003,
        0.001,
        -0.002,
        -0.002,
        -0.004,
        0.004,
        -0.006,
        0.002,
    ]
    for step in range(len(strains)):
        var eps = strains[step]
        for lane in range(len(defs)):
            uniaxial_set_trial_strain(defs[lane], states[lane], eps)
            var out = mixed.set_trial_mixed(1, lane, eps, 0.0, thermal)
            assert_true(fiber_same_bits(out[0], states[lane].sig_t))
            assert_true(fiber_same_bits(out[1], states[lane].tangent_t))
        if step % 3 == 1:
            mixed.finish_range[False](1, 2)
            for lane in range(len(defs)):
                uniaxial_revert_trial(states[lane])
        else:
            mixed.finish_range[True](1, 2)
            for lane in range(len(defs)):
                uniaxial_commit(states[lane])
        for lane in range(len(defs)):
            var initial = uni_mat_initial_tangent(defs[lane])
            _check_compact_trial(mixed.response(1, lane, False, initial), states[lane])
            var committed = mixed.response(1, lane, True, initial)
            assert_true(fiber_same_bits(committed.strain, states[lane].eps_c))
            assert_true(fiber_same_bits(committed.stress, states[lane].sig_c))
            assert_true(fiber_same_bits(committed.tangent, states[lane].tangent_c))
            # Instance 0 remained untouched.
            var untouched = mixed.response(0, lane, True, initial)
            assert_true(fiber_same_bits(untouched.strain, 0.0))


def _test_compact_section_caching() raises:
    var epp = lower_elastic_pp(29000.0, 0.002, -0.002, 0.0)
    var eml_points: List[StressStrainPoint] = [
        StressStrainPoint(-0.01, -30.0),
        StressStrainPoint(-0.002, -10.0),
        StressStrainPoint(0.0, 0.0),
        StressStrainPoint(0.002, 12.0),
        StressStrainPoint(0.01, 24.0),
    ]
    var eml = lower_multilinear("ElasticMultiLinear", eml_points^, 0.0)
    var fibers: List[FiberCell] = [
        FiberCell(-1.0, -0.5, 1.0, 0),
        FiberCell(1.0, 0.5, 1.0, 0),
    ]
    var epp_mats: List[UniMaterialDef] = [epp]
    var sec2_epp = _build_fiber_section2d_def(0, 2, 0.0, fibers, epp_mats)
    var sec3_epp = _build_fiber_section3d_def(0, 2, 0.0, 0.0, fibers, epp_mats)
    assert_equal(sec2_epp.runtime_other_states.uniform_kind(), CompactKind.ElasticPP)
    assert_equal(sec3_epp.runtime_other_states.uniform_kind(), CompactKind.ElasticPP)
    assert_true(sec2_epp.runtime_other_states.cacheable_trial())
    assert_true(sec3_epp.runtime_other_states.cacheable_trial())
    var states: List[UniMaterialState] = []
    var off2 = fiber_section2d_runtime_alloc_instances(sec2_epp, 1)
    _ = fiber_section3d_runtime_alloc_instances(sec3_epp, 1)
    var r2a = fiber_section2d_set_trial_from_offset(sec2_epp, states, off2, 2, 0.003, 0.001)
    assert_true(sec2_epp.trial_response[0].valid)
    var r2b = fiber_section2d_set_trial_from_offset(sec2_epp, states, off2, 2, 0.003, 0.001)
    assert_true(fiber_same_bits(r2a.axial_force, r2b.axial_force))
    assert_true(fiber_same_bits(r2a.k11, r2b.k11))
    var r3a = fiber_section3d_set_trial_instance(sec3_epp, 0, 0.003, 0.001, -0.0005)
    assert_true(sec3_epp.trial_response[0].valid)
    var r3b = fiber_section3d_set_trial_instance(sec3_epp, 0, 0.003, 0.001, -0.0005)
    assert_true(fiber_same_bits(r3a.axial_force, r3b.axial_force))
    assert_true(fiber_same_bits(r3a.k11, r3b.k11))

    # ElasticMultiLinear is not idempotent at an exact knot after descent, so
    # trial_response caching stays disabled for it.
    var eml_mats: List[UniMaterialDef] = [eml]
    var sec2_eml = _build_fiber_section2d_def(0, 2, 0.0, fibers, eml_mats)
    var sec3_eml = _build_fiber_section3d_def(0, 2, 0.0, 0.0, fibers, eml_mats)
    assert_false(sec2_eml.runtime_other_states.cacheable_trial())
    assert_false(sec3_eml.runtime_other_states.cacheable_trial())
    var off2_eml = fiber_section2d_runtime_alloc_instances(sec2_eml, 1)
    _ = fiber_section3d_runtime_alloc_instances(sec3_eml, 1)
    var first = fiber_section2d_set_trial_from_offset(sec2_eml, states, off2_eml, 2, -0.002, 0.0)
    assert_equal(len(sec2_eml.trial_response), 0)
    assert_equal(len(sec3_eml.trial_response), 0)
    var second = fiber_section2d_set_trial_from_offset(sec2_eml, states, off2_eml, 2, -0.002, 0.0)
    assert_true(first.k11 != second.k11)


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


def _test_concrete02_without_tension() raises:
    var material = lower_concrete[True, True](-4.0, -0.002, -0.8, -0.006, (0.1, 0.0, 0.0))
    var envelope = _concrete02_tens_envlp_simd[2](
        SIMD[DType.float64, 2](material.p0),
        SIMD[DType.float64, 2](material.p1),
        SIMD[DType.float64, 2](material.p5),
        SIMD[DType.float64, 2](material.p6),
        SIMD[DType.float64, 2](0.0, 0.001),
    )
    assert_equal(envelope[0][0], 0.0)
    assert_equal(envelope[1][0], 4000.0)
    assert_equal(envelope[0][1], 0.0)
    assert_equal(envelope[1][1], 1.0e-10)


def _test_force_beam_compatibility_retry() raises:
    var epp = lower_elastic_pp(100.0, 0.01, -0.01, 0.0)
    var second = lower_elastic_pp(100.0, 200.0, -200.0, 0.0)
    var materials: List[UniMaterialDef] = [epp, second]
    var fibers: List[FiberCell] = [FiberCell(-1.0, 0.0, 1.0, 0), FiberCell(1.0, 0.0, 1.0, 1)]
    var loads: List[ElementLoadInput] = []
    var indices: List[Int] = []
    var states: List[UniMaterialState] = []
    var reference_basic: List[Float64] = []
    var reference_force: List[Float64] = []
    var reference_tangent: List[List[Float64]] = []
    comptime num_points = 3
    var count = force_beam_column2d_fiber_state_count(num_points)

    for inject_failure in [False, True]:
        var section = _build_fiber_section2d_def(0, len(fibers), 0.0, fibers, materials)
        var offset = fiber_section2d_runtime_alloc_instances(section, num_points)
        var basic: List[Float64] = []
        basic.resize(count, 0.0)
        var scratch = ForceBeamColumn2dScratch()
        var metrics = RuntimeProfileMetrics()
        metrics.enabled = True
        var tangent: List[List[Float64]] = []
        var force: List[Float64] = []
        var accepted: List[Float64] = []

        for extension in [0.0025, 100.0 if inject_failure else 0.0025, -0.0025]:
            var displacement: List[Float64] = [0.0, 0.0, 0.0, extension, 0.0, 0.0]
            force_beam_column2d_global_tangent_and_internal(
                0,
                0.0,
                0.0,
                1.0,
                0.0,
                displacement,
                loads,
                indices,
                indices,
                0.0,
                section,
                fibers,
                materials,
                states,
                indices,
                offset,
                num_points * len(fibers),
                "Linear",
                "Lobatto",
                num_points,
                basic,
                0,
                count,
                metrics,
                scratch,
                tangent,
                force,
            )

            if extension == 100.0:
                # Once the first fiber yields, the remaining fiber cannot supply
                # independent axial and bending stiffness. Even after four
                # cutbacks the failure occurs in the first integration point.
                assert_true(scratch.compatibility_failed)
                assert_true(metrics.subdivision_fallback_iterations >= 4)
                for i in range(count):
                    assert_true(fiber_same_bits(basic[i], accepted[i]))
                for point in range(num_points):
                    var eps0 = basic[3 + point]
                    var kappa = basic[3 + num_points + point]
                    assert_true(
                        section.trial_response[point].matches(SIMD[DType.float64, 2](eps0, kappa))
                    )
            else:
                assert_false(scratch.compatibility_failed)
                if extension > 0.0:
                    accepted = basic.copy()
            # The caller clears this status before using the scratch again.
            scratch.compatibility_failed = False

        assert_true(abs(force[3] + 0.5) < 1.0e-12)
        if inject_failure:
            for i in range(count):
                assert_true(fiber_same_bits(basic[i], reference_basic[i]))
            for i in range(6):
                assert_true(fiber_same_bits(force[i], reference_force[i]))
                for j in range(6):
                    assert_true(fiber_same_bits(tangent[i][j], reference_tangent[i][j]))

            # Give the restored force a small compatibility residual while
            # leaving the committed section strain and nodal displacement
            # unchanged. OpenSees refreshes the force after a domain revert.
            basic[0] += 0.125
            scratch.update_after_revert = True
            force_beam_column2d_global_tangent_and_internal(
                0.0,
                0.0,
                1.0,
                0.0,
                [0.0, 0.0, 0.0, -0.0025, 0.0, 0.0],
                section,
                fibers,
                materials,
                states,
                indices,
                offset,
                num_points * len(fibers),
                "Linear",
                "Lobatto",
                num_points,
                basic,
                0,
                count,
                scratch,
                tangent,
                force,
            )
            assert_false(scratch.compatibility_failed)
            assert_true(abs(force[3] + 0.5) < 1.0e-12)
            for i in range(3, 3 + 2 * num_points):
                assert_true(fiber_same_bits(basic[i], reference_basic[i]))
        else:
            reference_basic = basic^
            reference_force = force^
            reference_tangent = tangent^


def _test_force_beam_uses_accepted_section_response() raises:
    var concrete = lower_concrete[True, True](-4.0, -0.002, -0.8, -0.006, (0.1, 0.5, 280.0))
    var materials: List[UniMaterialDef] = [concrete]
    var fibers: List[FiberCell] = [FiberCell(-1.0, 0.0, 1.0, 0), FiberCell(1.0, 0.0, 1.0, 0)]
    var loads: List[ElementLoadInput] = []
    var indices: List[Int] = []
    var states: List[UniMaterialState] = []
    comptime num_points = 3
    var count = force_beam_column2d_fiber_state_count(num_points)
    var section = _build_fiber_section2d_def(0, len(fibers), 0.0, fibers, materials)
    var offset = fiber_section2d_runtime_alloc_instances(section, num_points)
    var basic = List[Float64](length=count, fill=0.0)
    var tangent: List[List[Float64]] = []
    var force: List[Float64] = []
    var scratch = ForceBeamColumn2dScratch()

    for extension in [0.0, -0.0001]:
        var displacement: List[Float64] = [0.0, 0.0, 0.0, extension, 0.0, 0.0]
        force_beam_column2d_global_tangent_and_internal(
            0,
            0.0,
            0.0,
            1.0,
            0.0,
            displacement,
            loads,
            indices,
            indices,
            0.0,
            section,
            fibers,
            materials,
            states,
            indices,
            offset,
            num_points * len(fibers),
            "Linear",
            "Lobatto",
            num_points,
            basic,
            0,
            count,
            scratch,
            tangent,
            force,
            iterations=(1, 1.0),
        )
        assert_false(scratch.compatibility_failed)
        if extension == 0.0:
            # Simulate temporary material responses left by a rejected compatibility scheme.
            # A Concrete02 evaluation at zero strain retains this compressive response.
            for point in range(num_points):
                var result = fiber_section2d_set_trial_from_offset(
                    section, states, offset + point * len(fibers), len(fibers), -0.001, 0.0
                )
                assert_true(abs(result.axial_force + 6.0) < 1.0e-12)

    assert_true(abs(force[3] + 0.78) < 1.0e-12)


def _test_force_beam_corotational_transform() raises:
    # Local input and pinned OpenSeesPy output from the SteelFrame pushover.
    var u: List[Float64] = [
        -0.16247317580338355,
        -6.252995061449836,
        -0.030595840961127205,
        -0.24163019064329905,
        -11.164310384290989,
        -0.012714904209633048,
    ]
    var basic = force_beam_column2d_basic_displacement(180.0, u, True)
    assert_true(fiber_same_bits(basic[0], -0.01213719061220786))
    assert_true(fiber_same_bits(basic[1], -0.0033055285740173877))
    assert_true(fiber_same_bits(basic[2], 0.01457540817747677))

    u = [0.0, 0.0, 0.0, 179.948241591871 - 180.0, -6.265703312536699, 0.0]
    var tangent: List[List[Float64]] = []
    var force: List[Float64] = []
    _force_beam_column2d_corotational_basic_to_global(
        180.0,
        0.0,
        1.0,
        u,
        91.8392530313931,
        8446.965734514528,
        6246.667512083305,
        1641.5597145185889,
        -1345.061894791346,
        -672.5309473956721,
        -1345.0618947913456,
        32685.623393497837,
        16342.81169674893,
        -672.5309473956721,
        16342.811696748928,
        485291.29383831227,
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        tangent,
        force,
    )
    assert_true(fiber_same_bits(tangent[1][1], 1640.4039921831488))
    assert_true(fiber_same_bits(tangent[4][1], -1640.4039921831488))


def _test_source_ordered_steel01() raises:
    var steel = UniMaterialDef(
        UniMaterialTypeTag.Steel01,
        50.0,
        29000.0,
        0.01,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    var fibers: List[FiberCell] = [FiberCell(0.0, 0.0, 1.0, 0)]
    var materials: List[UniMaterialDef] = [steel]
    var section = _build_fiber_section2d_def(0, 1, 0.0, fibers, materials)
    var offset = fiber_section2d_runtime_alloc_instances(section, 1)
    section.reference_order = True
    var states: List[UniMaterialState] = []
    # OpenSees 3.8.0 testUniaxialMaterial commits each setStrain call.
    var strain: List[Float64] = [0.00047, 0.00176, 0.00221, 0.00199, -0.0015, -0.003, -0.0028]
    var stress: List[Float64] = [
        13.629999999999999,
        50.0104,
        50.1409,
        43.7609,
        -49.935,
        -50.37,
        -44.56999999999999,
    ]
    var tangent: List[Float64] = [29000.0, 290.0, 290.0, 29000.0, 290.0, 290.0, 29000.0]
    for i in range(len(strain)):
        _fiber_section2d_runtime_apply_steel01(steel, section, 0, strain[i])
        assert_equal(section.runtime_sig_t[0], stress[i])
        assert_equal(section.runtime_tangent_t[0], tangent[i])
        fiber_section2d_commit_from_offset(section, states, offset, 1)
