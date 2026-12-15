"""Controls for unilateral penalty contact and friction readback."""

import pytest

from .contact import CASES, audit


def _rows():
    normal, support, tangent = 10000, 180, 4000
    penetration = 24 / (normal + support)
    pressure = normal * penetration
    bound = 0.35 * pressure
    transition = bound * (1 + support / tangent)
    open_x, open_y = (transition / 2) / support, 8 / support
    stick_x = bound / (2 * tangent)
    slip_x = (2 * transition - bound) / support
    return [
        [open_x, open_y, 0, 0, 0, 0, 0, -open_y],
        [
            stick_x,
            -penetration,
            bound / 2,
            -pressure,
            -bound / 2,
            pressure,
            pressure,
            penetration,
        ],
        [
            slip_x,
            -penetration,
            bound,
            -pressure,
            -bound,
            pressure,
            pressure,
            penetration,
        ],
        [
            -slip_x,
            -penetration,
            -bound,
            -pressure,
            bound,
            pressure,
            pressure,
            penetration,
        ],
    ]


class Replay:
    def __init__(self, rows):
        self.rows = iter(rows)

    def tcl(self, _):
        return next(self.rows)


def test_contact_accepts_finite_penalty_and_both_sliding_directions():
    claims = audit(CASES[0], Replay(_rows()))
    assert set(claims) == set(CASES[0].properties)
    assert {claim["verdict"] for claim in claims.values()} == {"pass"}


@pytest.mark.parametrize(
    "state, columns, claim",
    [
        (0, (6,), "normal_complementarity"),
        (2, (0,), "stick_slip_equilibrium"),
        (2, (2, 4), "friction_force_readback"),
        (2, (4,), "contact_action_reaction"),
    ],
)
def test_contact_detects_corrupted_observables(state, columns, claim):
    rows = _rows()
    for column in columns:
        rows[state][column] = 0.1 if state == 0 else 0
    assert audit(CASES[0], Replay(rows))[claim]["verdict"] == "contradicted"
