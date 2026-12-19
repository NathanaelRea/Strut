"""Controls for the independent continuum checks. No solver binaries required."""

from random import Random

import numpy as np
import pytest

from .continuum import (
    CASES,
    _convergence,
    _manufactured,
    _material,
    _mesh,
    audit,
    generate,
)


def test_manufactured_body_force_balances_stress_gradient():
    parameters = CASES[1].parameters
    amplitude = np.array(parameters["amplitude"])
    material = _material(parameters)
    points = np.array([[0.14, 0.52], [0.65, 0.38], [0.84, 0.73]])
    step = 1e-5
    gradients = []
    for axis in np.eye(2):
        _, strain_plus, _ = _manufactured(points + step * axis, amplitude, material)
        _, strain_minus, _ = _manufactured(points - step * axis, amplitude, material)
        gradients.append(((strain_plus - strain_minus) @ material.T) / (2 * step))
    dx, dy = gradients
    _, _, force = _manufactured(points, amplitude, material)
    divergence = np.column_stack([dx[:, 0] + dy[:, 2], dx[:, 2] + dy[:, 1]])
    np.testing.assert_allclose(force + divergence, 0, atol=1e-8)
    boundary, _, on_boundary = _mesh(4)
    displacement, _, _ = _manufactured(boundary[on_boundary], amplitude, material)
    np.testing.assert_array_equal(displacement, 0)


def test_convergence_requires_expected_order_and_finest_accuracy():
    n = np.array([4, 8, 16])
    for errors, expected in (
        (0.6 / n**2, "pass"),
        (0.01 / n, "contradicted"),
        (10.0 / n**2, "contradicted"),
        (np.zeros(len(n)), "inconclusive"),
    ):
        assert _convergence(n, errors, 2, 0.02)["verdict"] == expected


class ZeroResponse:
    def tcl(self, script):
        nodes = script.count("\nnode ")
        elements = script.count("\nelement quad ")
        patch_size = 24 * elements + 4 if "eleResponse" in script else 0
        return [0.0] * (2 * nodes + patch_size)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_suppressed_responses_fail_audits(case):
    claims = audit(case, ZeroResponse())
    assert set(claims) == set(case.properties)
    assert {result["verdict"] for result in claims.values()} == {"contradicted"}


def test_seeded_generation_replays_alternating_problems():
    first = Random(36)
    second = Random(36)
    for index, problem in enumerate(("patch", "refinement", "patch", "refinement")):
        case = generate(first, index)
        assert case == generate(second, index)
        assert case.name == f"continuum-{index}"
        assert case.parameters["problem"] == problem
        assert case.family == "quad"
