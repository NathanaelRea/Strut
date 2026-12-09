"""Compact shell rebar points and the revert-based step base.

Plain Steel02 and Elastic PlateRebar layers keep their state in a
`ShellRebarPoint` instead of a generic uniaxial state, and a step base restores
plain uniaxial states by reverting them instead of copying them back. Both must
reproduce the generic path bit for bit.
"""

from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_true

from field_compare import assert_no_field_differences
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_commit,
    uniaxial_revert_is_identity,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)
from materials.uniaxial.catalogue import (
    lower_concrete,
    lower_elastic,
    lower_elastic_pp,
    lower_steel01,
    lower_steel02,
)
from materials.uniaxial.fatigue import FatigueParameters
from sections.shell_rebar_bank import (
    ShellRebarBank,
    ShellRebarKind,
    ShellRebarPoint,
    ShellRebarStepBase,
    shell_rebar_kind,
)
from solver.run_case.analysis_context import UniaxialStepBase


def _same(a: Float64, b: Float64) -> Bool:
    return bitcast[DType.uint64](a) == bitcast[DType.uint64](b)


def _assert_point_matches(point: ShellRebarPoint, state: UniMaterialState, label: String) raises:
    """The point holds exactly the response and history of the generic state."""
    var same = (
        _same(point.strain, state.eps_t)
        and _same(point.stress, state.sig_t)
        and _same(point.tangent, state.tangent_t)
        and _same(point.committed_strain, state.eps_c)
        and _same(point.committed_stress, state.sig_c)
        and _same(point.committed_tangent, state.tangent_c)
    )
    if point.kind == ShellRebarKind.Steel02:
        ref h = point.history
        ref c = point.committed_history
        same = (
            same
            and _same(h.epsmin, state.s2_epsmin_t)
            and _same(h.epsmax, state.s2_epsmax_t)
            and _same(h.epspl, state.s2_epspl_t)
            and _same(h.epss0, state.s2_epss0_t)
            and _same(h.sigs0, state.s2_sigs0_t)
            and _same(h.epsr, state.s2_epsr_t)
            and _same(h.sigr, state.s2_sigr_t)
            and h.kon == state.s2_kon_t
            and _same(c.epsmin, state.s2_epsmin_c)
            and _same(c.epsmax, state.s2_epsmax_c)
            and _same(c.epspl, state.s2_epspl_c)
            and _same(c.epss0, state.s2_epss0_c)
            and _same(c.sigs0, state.s2_sigs0_c)
            and _same(c.epsr, state.s2_epsr_c)
            and _same(c.sigr, state.s2_sigr_c)
            and c.kon == state.s2_kon_c
        )
    assert_true(same, label + ": rebar point differs from the generic state")
    assert_equal(point.revert_is_identity(), uniaxial_revert_is_identity(state), label)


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


def _check_rebar(definition: UniMaterialDef, kind: Int, peak: Float64, label: String) raises:
    assert_equal(shell_rebar_kind(definition, False), kind, label + " kind")
    var bank = ShellRebarBank()
    bank.points.append(ShellRebarPoint(kind, UniMaterialState(definition)))
    bank.compact_count = 1
    var no_generic = List[UniMaterialState]()
    var generic = UniMaterialState(definition)
    _assert_point_matches(bank.points[0], generic, label + " initial")
    var path = _strain_path(peak)
    var committed = 0.0
    for i in range(len(path)):
        var target = path[i]
        var step = label + " step " + String(i)
        var states = bank.states(no_generic)
        # Newton-like iterates, then the accepted strain.
        var iterates: List[Float64] = [target + 0.3 * (target - committed), target, target]
        for strain in iterates:
            var response = states.set_trial(definition, 0, strain)
            uniaxial_set_trial_strain(definition, generic, strain)
            assert_true(
                _same(response[0], generic.sig_t) and _same(response[1], generic.tangent_t),
                step + " response",
            )
            _assert_point_matches(bank.points[0], generic, step + " trial")
        if i % 4 == 3:
            # A failed attempt: revert, then retry the same strain.
            bank.revert()
            uniaxial_revert_trial(generic)
            _assert_point_matches(bank.points[0], generic, step + " revert")
            _ = states.set_trial(definition, 0, target)
            uniaxial_set_trial_strain(definition, generic, target)
        bank.commit()
        uniaxial_commit(generic)
        _assert_point_matches(bank.points[0], generic, step + " commit")
        committed = target


def test_steel02_rebar_matches_generic_state() raises:
    _check_rebar(
        lower_steel02[True](60.0, 29000.0, 0.02, None, None, None),
        ShellRebarKind.Steel02,
        0.01,
        "Steel02",
    )
    _check_rebar(
        lower_steel02[True](
            60.0, 29000.0, 0.01, (18.0, 0.925, 0.15), (0.04, 1.0, 0.04, 1.0), Float64(10.0)
        ),
        ShellRebarKind.Steel02,
        0.01,
        "Steel02 isotropic with initial stress",
    )


def test_elastic_rebar_matches_generic_state() raises:
    _check_rebar(lower_elastic(29000.0, 0.0, 0.0, False), ShellRebarKind.Elastic, 0.01, "Elastic")
    _check_rebar(
        lower_elastic(29000.0, 0.0, 14500.0, True),
        ShellRebarKind.Elastic,
        0.01,
        "Elastic asymmetric",
    )


def test_rebar_kind_selection() raises:
    var steel02 = lower_steel02[True](60.0, 29000.0, 0.02, None, None, None)
    assert_equal(shell_rebar_kind(steel02, False), ShellRebarKind.Steel02)
    # Thermal layers keep the generic thermal material update.
    assert_equal(shell_rebar_kind(steel02, True), ShellRebarKind.Generic)
    var fatigued = lower_steel02[True](60.0, 29000.0, 0.02, None, None, None)
    fatigued.fatigue = FatigueParameters(1.0, 0.191, -0.458, -1.0e16, 1.0e16)
    assert_equal(shell_rebar_kind(fatigued, False), ShellRebarKind.Generic)
    var elastic = lower_elastic(29000.0, 0.0, 0.0, False)
    assert_equal(shell_rebar_kind(elastic, False), ShellRebarKind.Elastic)
    var steel01 = lower_steel01[True](False, 60.0, 29000.0, 0.02, 0.0, None, 0.0, None)
    assert_equal(shell_rebar_kind(steel01, False), ShellRebarKind.Generic)
    var concrete = lower_concrete[True, True](-4.0, -0.002, -0.8, -0.006)
    assert_equal(shell_rebar_kind(concrete, False), ShellRebarKind.Generic)


def test_step_base_restores_every_field() raises:
    var definitions: List[UniMaterialDef] = [
        lower_steel02[True](60.0, 29000.0, 0.02, None, None, None),
        lower_concrete[True, True](-4.0, -0.002, -0.8, -0.006),
        lower_elastic(29000.0, 0.0, 14500.0, True),
        # ElasticPP keeps its trial tangent on revert, so the base copies it.
        lower_elastic_pp(29000.0, 60.0, 60.0, 0.0),
        lower_steel02[True](60.0, 29000.0, 0.02, None, None, None),
        # An actuator channel: its control strain is written outside the material.
        lower_elastic(29000.0, 0.0, 0.0, False),
        lower_steel01[True](False, 60.0, 29000.0, 0.02, 0.0, None, 0.0, None),
        lower_steel01[True](False, 60.0, 29000.0, 0.02, 0.05, 1.0, 0.05, 1.0),
        lower_concrete[False, True](-4.0, -0.002, -0.8, -0.006),
    ]
    var states = List[UniMaterialState]()
    for i in range(len(definitions)):
        states.append(UniMaterialState(definitions[i]))
    var history: List[Float64] = [0.004, -0.003, 0.006, -0.001]
    for strain in history:
        for i in range(len(states)):
            uniaxial_set_trial_strain(definitions[i], states[i], strain)
            uniaxial_commit(states[i])
    states[5].actuator_control_strain = 1.0e-4
    var actuator_ids: List[Int] = [5]
    var base = UniaxialStepBase()
    # Round 0: state 4's trial has moved since its commit, so it is copied.
    # Round 1: state 0's has instead; the base reuses its slots for new ids.
    var moved: List[Int] = [4, 0]
    var expected: List[List[Int]] = [[3, 4, 5], [0, 3, 5]]
    for round in range(2):
        if round == 1:
            uniaxial_commit(states[4])
        uniaxial_set_trial_strain(definitions[moved[round]], states[moved[round]], 0.0015)
        base.save(states, actuator_ids)
        assert_equal(base.count, len(expected[round]))
        for k in range(base.count):
            assert_equal(base.ids[k], expected[round][k])
        var saved = states.copy()
        # A failed attempt moves every trial state and the actuator channel.
        for i in range(len(states)):
            uniaxial_set_trial_strain(definitions[i], states[i], -0.002 * Float64(i + 1))
        states[5].actuator_control_strain = 3.0e-4
        base.restore(states)
        for i in range(len(states)):
            assert_no_field_differences(
                states[i], saved[i], "round " + String(round) + " state " + String(i)
            )


def test_rebar_bank_step_base_restores_points() raises:
    var steel02 = lower_steel02[True](60.0, 29000.0, 0.02, None, None, None)
    var elastic = lower_elastic(29000.0, 0.0, 0.0, False)
    var steel01 = lower_steel01[True](False, 60.0, 29000.0, 0.02, 0.0, None, 0.0, None)
    var generic = List[UniMaterialState]()
    generic.append(UniMaterialState(steel01))
    var bank = ShellRebarBank()
    bank.points.append(ShellRebarPoint(ShellRebarKind.Steel02, UniMaterialState(steel02)))
    bank.points.append(ShellRebarPoint(ShellRebarKind.Elastic, UniMaterialState(elastic)))
    bank.points.append(ShellRebarPoint(0))
    bank.points.append(ShellRebarPoint(ShellRebarKind.Steel02, UniMaterialState(steel02)))
    bank.compact_count = 3
    var definitions: List[UniMaterialDef] = [steel02, elastic, steel01, steel02]
    var states = bank.states(generic)
    var history: List[Float64] = [0.004, -0.003, 0.006]
    for strain in history:
        for slot in range(len(definitions)):
            _ = states.set_trial(definitions[slot], slot, strain)
        bank.commit()
        uniaxial_commit(generic[0])
    _ = states.set_trial(definitions[3], 3, 0.0012)
    var base = ShellRebarStepBase()
    bank.save_step(base)
    # Only the compact point whose trial moved is copied.
    assert_equal(base.count, 1)
    assert_equal(base.ids[0], 3)
    var saved = bank.points.copy()
    var saved_generic = generic[0].copy()
    for slot in range(len(definitions)):
        _ = states.set_trial(definitions[slot], slot, -0.003)
    bank.restore_step(base)
    for i in range(len(saved)):
        assert_no_field_differences(bank.points[i], saved[i], "point " + String(i))
    # Generic points belong to the uniaxial step base: the bank leaves them alone.
    assert_true(
        not _same(generic[0].eps_t, saved_generic.eps_t), "generic rebar state was restored"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
