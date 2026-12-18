from dataclasses import replace
from random import Random

import numpy as np
import pytest

from . import statics
from .runner import ProbeError


def test_analytical_right_angle_truss():
    model = statics.Truss(
        np.array([[-3, 0], [0, -4], [0, 0]]),
        np.array([2, 3]),
        np.array([60, 40]),
    )
    result = statics.analytical(model, np.array([8, -12]))
    np.testing.assert_allclose(result.displacement, [0.2, -0.4])
    np.testing.assert_allclose(result.reactions, [[-8, 0], [0, 12]])
    np.testing.assert_allclose(result.axial, [8, -12])


def test_balanced_force_pair_still_fails_moment_check():
    case = statics.CASES[0]
    params = case.parameters
    model = statics.Truss(
        *(np.array(params[key]) for key in ("points", "areas", "moduli"))
    )
    load, dual_load = (np.array(params[key]) for key in ("load", "dual_load"))
    primary = statics.analytical(model, load)
    dual = statics.analytical(model, dual_load)
    combined = statics.analytical(model, load + dual_load)
    corrupted = replace(
        primary, reactions=primary.reactions + np.array([[0, 2], [0, -2]])
    )
    claims = statics._static_claims(model, load, dual_load, corrupted, dual, combined)
    assert claims["force_balance"]["verdict"] == "pass"
    for claim in ("moment_balance", "analytical_reactions", "superposition"):
        assert claims[claim]["verdict"] == "contradicted"

    corrupted = replace(primary, axial=primary.axial * 1.15)
    claims = statics._static_claims(model, load, dual_load, corrupted, dual, combined)
    assert claims["reciprocity"]["verdict"] == "pass"
    assert claims["virtual_work"]["verdict"] == "contradicted"
    assert claims["analytical_axial_forces"]["verdict"] == "contradicted"


def test_finite_rotation_distinguishes_objective_and_linear_trusses():
    class ProjectedForceRunner:
        """Impose the requested motion, but always compute linearized strains."""

        def tcl(self, script):
            prescribed = [
                float(line.split()[-1])
                for line in script.splitlines()
                if line.startswith("sp ")
            ]
            params = statics.DEFAULT_MODEL
            model = statics.Truss(
                *(np.array(params[key]) for key in ("points", "areas", "moduli"))
            )
            directions, _ = model.geometry()
            motion = np.asarray(prescribed).reshape(3, 2)
            axial = model.stiffness() * ((motion[2] - motion[:2]) * directions).sum(
                axis=1
            )
            return [*prescribed, *axial]

    runner = ProjectedForceRunner()
    linear = statics.audit(statics.CASES[1], runner)
    assert all(claim["verdict"] == "pass" for claim in linear.values())

    objective = statics.audit(statics.CASES[2], runner)
    assert objective["rigid_translation"]["verdict"] == "pass"
    assert objective["finite_rotation_objectivity"]["verdict"] == "contradicted"


def test_seeded_geometry_is_reproducible_and_well_conditioned():
    rng = Random(947)
    cases = [statics.generate(rng, i) for i in range(8)]
    assert cases[0] == statics.generate(Random(947), 0)
    assert len({case.name for case in cases}) == 8
    for case in cases:
        points = np.array(case.parameters["points"])
        assert np.linalg.cond(points[2] - points[:2]) < 5


def test_truncated_solver_row_is_rejected():
    with pytest.raises(ProbeError, match="Expected eight"):
        statics.Response.read([0.0] * 7)


def test_three_zero_modes_alone_do_not_prove_stability():
    model = statics.Truss(np.array([[0, 0], [1, 0], [0, 1]]), np.ones(2), np.ones(2))
    b = np.array([[-1, 0, 1, 0, 0, 0], [0, -1, 0, 0, 0, 1], [0, 0, 1, -1, -1, 1]])
    k = b.T @ np.diag([1, 1, 1 / np.sqrt(8)]) @ b
    assert all(
        c["verdict"] == "pass" for c in statics._triangle_claims(model, k).values()
    )
    claims = statics._triangle_claims(model, -k)
    assert claims["rigid_body_nullspace"]["verdict"] == "pass"
    assert claims["nullity"]["verdict"] == "pass"
    assert claims["nonnegative_strain_energy"]["verdict"] == "contradicted"
    assert (
        statics._triangle_claims(model, k * 0)["nullity"]["verdict"] == "contradicted"
    )
