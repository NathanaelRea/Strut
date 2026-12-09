"""Tag-dispatched commit and revert must match the generic path field for field.

`uniaxial_commit` and `uniaxial_revert_trial` classify a plain Elastic,
Steel01, Steel02, Concrete01 or Concrete02 state once and from then on copy
only that material's history. Each test drives two copies of one state through
the same trial strains, forces one copy down the generic path, and compares
every field of the two after each commit and revert.
"""

from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_true

from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)
from materials.uniaxial.catalogue import (
    lower_concrete,
    lower_elastic,
    lower_steel01,
    lower_steel02,
)
from materials.uniaxial.core import UniPointKind
from tag_types import UniMaterialTypeTag


def _collect_differences[T: AnyType](a: T, b: T, prefix: String, mut differences: List[String]):
    """Append the name of every field that differs between `a` and `b`.

    Floats compare bit for bit, so -0.0 differs from 0.0. Lists compare by
    length and optionals by presence: the plain materials leave all of them
    empty. Other structs are compared field by field.
    """
    comptime names = reflect[T].field_names()
    comptime types = reflect[T].field_types()
    comptime for index in range(reflect[T].field_count()):
        comptime FieldType = types[index]
        var name = prefix + String(materialize[names[index]]())
        ref x = reflect[T].field_ref[index](a)
        ref y = reflect[T].field_ref[index](b)
        comptime if reflect[FieldType].name() == reflect[Float64].name():
            if bitcast[DType.uint64](rebind[Float64](x)) != bitcast[DType.uint64](
                rebind[Float64](y)
            ):
                differences.append(name)
        elif reflect[FieldType].name() == reflect[Int].name():
            if rebind[Int](x) != rebind[Int](y):
                differences.append(name)
        elif reflect[FieldType].name() == reflect[Bool].name():
            if rebind[Bool](x) != rebind[Bool](y):
                differences.append(name)
        elif conforms_to(FieldType, Sized):
            if len(x) != len(y):
                differences.append(name)
        elif conforms_to(FieldType, Boolable):
            if Bool(x) != Bool(y):
                differences.append(name)
        else:
            _collect_differences(x, y, name + ".", differences)


def _assert_same_state(
    dispatched: UniMaterialState, generic: UniMaterialState, label: String
) raises:
    var differences = List[String]()
    _collect_differences(dispatched, generic, "", differences)
    var unexpected = List[String]()
    for name in differences:
        # The generic copy is pinned to the generic path; nothing else may differ.
        if name != "point_kind":
            unexpected.append(name)
    if len(unexpected) != 0:
        var message = label + ": fields differ from the generic path:"
        for name in unexpected:
            message += " " + name
        raise Error(message)


def _set_trial(
    definition: UniMaterialDef, mut a: UniMaterialState, mut b: UniMaterialState, strain: Float64
):
    uniaxial_set_trial_strain(definition, a, strain)
    uniaxial_set_trial_strain(definition, b, strain)


def _strain_path(peak: Float64) -> List[Float64]:
    """Cycles of growing amplitude through tension and compression."""
    var path = List[Float64]()
    var amplitudes: List[Float64] = [0.1, -0.25, 0.5, -0.75, 1.0, -1.5, 2.0, -2.5, 0.3, 0.0]
    var current = 0.0
    for amplitude in amplitudes:
        var target = amplitude * peak
        for step in range(1, 7):
            path.append(current + (target - current) * Float64(step) / 6.0)
        current = target
    return path^


def _check_material(
    definition: UniMaterialDef, kind: Int, peak: Float64, label: String, revert_first: Bool
) raises:
    var dispatched = UniMaterialState(definition)
    var generic = UniMaterialState(definition)
    generic.point_kind = UniPointKind.Generic
    var committed = 0.0
    if revert_first:
        # Classification on a revert, before any commit.
        _set_trial(definition, dispatched, generic, 0.25 * peak)
        uniaxial_revert_trial(dispatched)
        uniaxial_revert_trial(generic)
        _assert_same_state(dispatched, generic, label + " first revert")
    var path = _strain_path(peak)
    for i in range(len(path)):
        var target = path[i]
        var step_label = label + " step " + String(i)
        # Newton-like iterates: overshoot, then settle on the target.
        _set_trial(definition, dispatched, generic, target + 0.3 * (target - committed))
        _set_trial(definition, dispatched, generic, target)
        if i % 4 == 3:
            # A failed step: revert, then retry the same target and commit it.
            uniaxial_revert_trial(dispatched)
            uniaxial_revert_trial(generic)
            _assert_same_state(dispatched, generic, step_label + " revert")
            _set_trial(definition, dispatched, generic, target)
        uniaxial_commit(dispatched)
        uniaxial_commit(generic)
        _assert_same_state(dispatched, generic, step_label + " commit")
        committed = target
        if i % 5 == 2:
            # Revert and commit with no trial update in between.
            uniaxial_revert_trial(dispatched)
            uniaxial_revert_trial(generic)
            _assert_same_state(dispatched, generic, step_label + " revert after commit")
            uniaxial_commit(dispatched)
            uniaxial_commit(generic)
            _assert_same_state(dispatched, generic, step_label + " commit after revert")
    # The dispatched copy must really have taken the tag path.
    assert_equal(dispatched.point_kind, kind, label + " point kind")
    assert_equal(generic.point_kind, UniPointKind.Generic, label + " generic kind")


def _check_both_ways(definition: UniMaterialDef, kind: Int, peak: Float64, label: String) raises:
    _check_material(definition, kind, peak, label, revert_first=False)
    _check_material(definition, kind, peak, label + " (revert first)", revert_first=True)


def test_elastic_matches_generic_path() raises:
    _check_both_ways(
        lower_elastic(29000.0, 0.0, 0.0, False), UniMaterialTypeTag.Elastic, 0.01, "Elastic"
    )
    _check_both_ways(
        lower_elastic(29000.0, 0.0, 14500.0, True),
        UniMaterialTypeTag.Elastic,
        0.01,
        "Elastic asymmetric",
    )


def test_steel01_matches_generic_path() raises:
    _check_both_ways(
        lower_steel01[True](False, 60.0, 29000.0, 0.02, 0.0, None, 0.0, None),
        UniMaterialTypeTag.Steel01,
        0.01,
        "Steel01",
    )
    # Isotropic hardening keeps its history in the Steel02 slots.
    _check_both_ways(
        lower_steel01[True](False, 60.0, 29000.0, 0.02, 0.05, 1.0, 0.05, 1.0),
        UniMaterialTypeTag.Steel01,
        0.01,
        "Steel01 isotropic",
    )


def test_steel02_matches_generic_path() raises:
    _check_both_ways(
        lower_steel02[True](60.0, 29000.0, 0.02, None, None, None),
        UniMaterialTypeTag.Steel02,
        0.01,
        "Steel02",
    )
    _check_both_ways(
        lower_steel02[True](
            60.0, 29000.0, 0.01, (18.0, 0.925, 0.15), (0.04, 1.0, 0.04, 1.0), Float64(10.0)
        ),
        UniMaterialTypeTag.Steel02,
        0.01,
        "Steel02 isotropic with initial stress",
    )


def test_concrete01_matches_generic_path() raises:
    _check_both_ways(
        lower_concrete[False, True](-4.0, -0.002, -0.8, -0.006),
        UniMaterialTypeTag.Concrete01,
        0.004,
        "Concrete01",
    )


def test_concrete02_matches_generic_path() raises:
    _check_both_ways(
        lower_concrete[True, True](-4.0, -0.002, -0.8, -0.006),
        UniMaterialTypeTag.Concrete02,
        0.004,
        "Concrete02",
    )
    _check_both_ways(
        lower_concrete[True, True](-5.0, -0.0025, -1.0, -0.01, (0.1, 0.5, 250.0)),
        UniMaterialTypeTag.Concrete02,
        0.004,
        "Concrete02 with tension",
    )


def test_comparison_sees_every_field() raises:
    # Guard against a comparison that silently skips fields.
    var definition = lower_steel02[True](60.0, 29000.0, 0.02, None, None, None)
    var a = UniMaterialState(definition)
    var b = UniMaterialState(definition)
    b.s2_kon_t = 2
    b.component.append(SIMD[DType.float64, 4](0.0))
    b.retain_trial_tangent = True
    b.hysteretic_t.energy = -0.0
    var differences = List[String]()
    _collect_differences(a, b, "", differences)
    assert_equal(len(differences), 4)
    assert_equal(differences[0], "s2_kon_t")
    assert_equal(differences[1], "component")
    assert_equal(differences[2], "retain_trial_tangent")
    assert_equal(differences[3], "hysteretic_t.energy")


def test_mismatched_unused_history_stays_generic() raises:
    # Steel02 never writes Concrete01's history. If those fields already
    # differ, skipping their copy would change the state, so the point must
    # keep the generic path, which copies them.
    var definition = lower_steel02[True](60.0, 29000.0, 0.02, None, None, None)
    var state = UniMaterialState(definition)
    state.min_strain_t = -1.0e-3
    uniaxial_set_trial_strain(definition, state, 1.0e-3)
    uniaxial_commit(state)
    assert_equal(state.point_kind, UniPointKind.Generic)
    assert_equal(state.min_strain_c, -1.0e-3)


def test_trial_only_state_is_not_classified() raises:
    var definition = lower_elastic(29000.0, 0.0, 0.0, False)
    var state = UniMaterialState(definition)
    state.trial_only = True
    uniaxial_set_trial_strain(definition, state, 1.0e-3)
    uniaxial_commit(state)
    uniaxial_revert_trial(state)
    assert_equal(state.point_kind, UniPointKind.Unclassified)
    assert_true(state.eps_c == 0.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
