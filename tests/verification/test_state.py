"""Controls for continuation and equivalent inertia loading."""

from math import sqrt

import numpy as np

from .state import _excitation_claims, _restart_claims


def test_restart_detects_lost_plastic_history_even_when_load_is_balanced():
    targets = np.array([2.0, 1.5, 0.5, -2.0, -1.5])
    forces = np.array([10.0, 5.0, -5.0, -10.0, -5.0])
    continuous = np.stack([targets, forces, forces + 3 * targets], axis=1)
    correct = _restart_claims(continuous, continuous, targets, 10.0, 1.0, 3.0)
    assert all(claim["verdict"] == "pass" for claim in correct.values())

    restarted = continuous.copy()
    restarted[1, 1:] += 5.0  # Losing tensile plastic strain caps this step at yield.
    claims = _restart_claims(continuous, restarted, targets, 10.0, 1.0, 3.0)
    assert claims["analysis_restart"]["verdict"] == "contradicted"
    assert claims["cyclic_force_history"]["verdict"] == "contradicted"
    assert claims["load_equilibrium"]["verdict"] == "pass"


def _ramp_newmark(time, mass, stiffness, ramp):
    # Independent predictor/corrector recurrence for the ramp test control.
    dt = time[1] - time[0]
    u, v, a = 0.0, 0.0, 0.0
    states = [(u, v, a)]
    for t in time[1:]:
        up = u + dt * v + dt**2 / 4 * a
        vp = v + dt / 2 * a
        a = (-mass * ramp * t - stiffness * up) / (mass + stiffness * dt**2 / 4)
        u, v = up + dt**2 / 4 * a, vp + dt / 2 * a
        states.append((u, v, a))
    return np.array(states).T


def test_missing_inertia_force_fails_equivalence_and_balance():
    mass, stiffness, ramp = 2.0, 25.0, -0.9
    dt = 0.2 * sqrt(mass / stiffness)
    time = np.arange(36) * dt
    explicit = _ramp_newmark(time, mass, stiffness, ramp)
    correct = _excitation_claims(explicit, explicit, time, mass, stiffness, ramp, dt)
    assert all(claim["verdict"] == "pass" for claim in correct.values())

    missing = _excitation_claims(
        np.zeros_like(explicit), explicit, time, mass, stiffness, ramp, dt
    )
    assert missing["equivalent_inertia_loading"]["verdict"] == "contradicted"
    assert missing["uniform_excitation_equilibrium"]["verdict"] == "contradicted"
    assert missing["explicit_load_trajectory"]["verdict"] == "pass"
