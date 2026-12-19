from random import Random

import numpy as np
import pytest

from . import beams


def test_cantilever_formula():
    beam = beams.Beam(length=2, area=4, modulus=5, inertia=1)
    np.testing.assert_allclose(
        beam.cantilever(axial=2, transverse=-3), [0.2, -1.2, -0.8, -4, 6, 6]
    )


def test_nodal_loads_match_distributed_virtual_work():
    beam = beams.Beam(length=2.4, area=0.35, modulus=50, inertia=0.22)
    axial, transverse = 3.7, -2.8
    start = np.array([0.4, -0.9, 0.27])
    end = np.array([-0.21, 0.63, 0.52])
    first, second = beam.nodal_loads(axial, transverse)
    nodal_work = first @ start + second @ end

    roots, weights = np.polynomial.legendre.leggauss(2)
    x = (roots + 1) / 2
    # Interpolate the arbitrary nodal virtual displacements and slopes.
    u = start[0] * (1 - x) + end[0] * x
    v = (
        (1 - x) ** 2 * (1 + 2 * x) * start[1]
        + x * (1 - x) ** 2 * beam.length * start[2]
        + x**2 * (3 - 2 * x) * end[1]
        - x**2 * (1 - x) * beam.length * end[2]
    )
    distributed_work = beam.length / 2 * weights @ (axial * u + transverse * v)
    assert nodal_work == pytest.approx(distributed_work)


def test_uniform_load_bug_detected_even_with_correct_equilibrium():
    case = beams.CASES[0]
    beam = beams.Beam(**beams.MODEL)
    expected = beam.cantilever(beams.LOAD["axial"], beams.LOAD["transverse"])
    wrong = expected.copy()
    wrong[0] = 0
    wrong[1:3] *= 1.25
    angle = beams.LOAD["angle"]
    rotated_wrong = np.concatenate(
        (beams._to_global(wrong[:3], angle), beams._to_global(wrong[3:], angle))
    )
    reversed_wrong = wrong.copy()
    reversed_wrong[0] = 2 * expected[0]

    class Runner:
        rows = iter((wrong, expected, rotated_wrong, reversed_wrong))

        def tcl(self, script):
            return next(self.rows).tolist()

    claims = beams.audit(case, Runner())
    assert tuple(claims) == case.properties
    for name in (
        "analytical_reactions",
        "nodal_load_displacement",
        "nodal_load_reactions",
        "coordinate_rotation",
    ):
        assert claims[name]["verdict"] == "pass"
    for name in ("analytical_displacement", "load_equivalence", "element_reversal"):
        assert claims[name]["verdict"] == "contradicted"


def test_ignoring_consistent_mass_is_detected():
    case = beams.CASES[-1]
    beam = beams.Beam(**beams.MODEL)

    class AlwaysLumpedRunner:
        def tcl(self, script):
            return [beam.axial_eigenvalue(beams.MASS["density"], consistent=False)]

    claims = beams.audit(case, AlwaysLumpedRunner())
    assert claims["lumped_mass_eigenvalue"]["verdict"] == "pass"
    assert claims["consistent_mass_eigenvalue"]["verdict"] == "contradicted"


def test_seeded_case_has_variable_loads_and_geometry():
    rng = Random(347)
    cases = [beams.generate(rng, i) for i in range(5)]
    first, second = cases[0], cases[4]
    assert first == beams.generate(Random(347), 0)
    assert first.name != second.name
    assert first.parameters.keys() == second.parameters.keys()
    assert all(
        first.parameters[key] != second.parameters[key] for key in first.parameters
    )
    assert [(case.family, case.properties) for case in cases[:4]] == [
        (case.family, case.properties) for case in beams.CASES
    ]
