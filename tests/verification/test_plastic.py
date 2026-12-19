"""Independent controls for the 3D plasticity experiment."""

import numpy as np
import pytest

from .plastic import (
    _CORNERS,
    CASES,
    _deviatoric,
    _history,
    _oracle,
    _strain_tensor,
    _tensor_norm,
    audit,
)


def test_oracle_distinguishes_elastic_loading_unloading_and_reverse_yield():
    parameters = CASES[0].parameters
    history = _history(parameters, hydrostatic=True)
    stress = _oracle(parameters, history)
    deviator = _deviatoric(stress)
    equivalent = np.sqrt(1.5) * _tensor_norm(deviator)
    np.testing.assert_allclose(
        equivalent, parameters["yield_stress"] * np.array([0.25, 1, 0.625, 1])
    )
    np.testing.assert_allclose(deviator[-1], -deviator[1])


class Replay:
    def __init__(self, rows):
        self.rows = iter(rows)

    def tcl(self, _):
        return next(self.rows)


def _rows(mutation):
    parameters = CASES[0].parameters
    rows = []
    for hydrostatic in (True, False):
        history = _history(parameters, hydrostatic)
        stress = _oracle(parameters, history)
        if mutation == "dilatancy":
            stress[1, :3] += 2
        elif mutation == "pressure_sensitivity" and hydrostatic:
            stress[1, 3] *= 1.1
        elif mutation == "elastic_only":
            engineering_strain = history / [1, 1, 1, 2, 2, 2]
            stress = 2 * parameters["shear"] * _deviatoric(engineering_strain)
            stress[:, :3] += (
                parameters["bulk"] * engineering_strain[:, :3].sum(axis=1)[:, None]
            )
        # Homogeneous stress times the integral of the nodal shape gradient.
        gradients = (2 * _CORNERS - 1) / 4
        stress_tensor = _strain_tensor(stress * [1, 1, 1, 2, 2, 2])
        forces = gradients @ stress_tensor
        motion = _CORNERS @ _strain_tensor(history)
        if mutation == "boundary_error":
            motion[-1, -1] = 0
        rows.append(np.concatenate([forces, motion], axis=1).flatten().tolist())
    return rows


def test_plastic_claims_accept_isochoric_reference():
    claims = audit(CASES[0], Replay(_rows(None)))
    assert set(claims) == set(CASES[0].properties)
    assert {claim["verdict"] for claim in claims.values()} == {"pass"}


@pytest.mark.parametrize(
    "mutation, claim",
    [
        ("dilatancy", "plastic_incompressibility"),
        ("pressure_sensitivity", "pressure_independence"),
        ("elastic_only", "plastic_incompressibility"),
        ("elastic_only", "j2_radial_return"),
        ("boundary_error", "imposed_strain_history"),
    ],
)
def test_plastic_claims_reject_mutated_responses(mutation, claim):
    assert audit(CASES[0], Replay(_rows(mutation)))[claim]["verdict"] == "contradicted"
