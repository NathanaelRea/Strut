"""Controls for the independent modal and transient claims."""

from math import atan, pi, sqrt

import numpy as np

from .dynamics import (
    _damped_claims,
    _modal_claims,
    _momentum_claims,
    _operators,
    _undamped_claims,
)


def test_scaled_modes_preserve_modal_basis_but_fail_mass_normalization():
    mass, stiffness = _operators(length=2, density=3, axial_rigidity=8)
    stiffness += np.eye(2) * 3
    values = np.array([1.0, 11.0])
    vectors = np.array([[1 / sqrt(6), 1 / sqrt(2)], [1 / sqrt(6), -1 / sqrt(2)]])
    assert all(
        claim["verdict"] == "pass"
        for claim in _modal_claims(values, vectors, mass, stiffness).values()
    )

    scaled = vectors * [-1.0, 0.5]
    claims = _modal_claims(values, scaled, mass, stiffness)
    assert {
        key for key, value in claims.items() if value["verdict"] == "contradicted"
    } == {"modal_mass_normalization"}


def test_duplicated_modes_fail_orthogonality_and_completeness():
    mass, stiffness = _operators(length=2, density=3, axial_rigidity=8)
    stiffness += 3 * np.eye(2)
    duplicate = np.full((2, 2), 1 / sqrt(6))
    claims = _modal_claims([1.0, 1.0], duplicate, mass, stiffness)
    assert claims["modal_mass_normalization"]["verdict"] == "pass"
    assert claims["generalized_eigen_residual"]["verdict"] == "pass"
    for key in ("eigenvalues", "modal_orthogonality", "modal_completeness"):
        assert claims[key]["verdict"] == "contradicted"


def test_lumping_can_preserve_total_mass_but_changes_mass_operator():
    expected_mass, _ = _operators(length=2, density=3, axial_rigidity=8)
    observed_mass = np.diag(expected_mass.sum(axis=1))
    time = np.array([0, 0.1, 0.2])
    drift = np.array([0.5, 0.5])
    claims = _momentum_claims(
        observed_mass,
        expected_mass,
        time,
        drift[:, None] * time,
        np.repeat(drift[:, None], len(time), axis=1),
        drift,
        6,
    )
    assert claims["mass_operator"]["verdict"] == "contradicted"
    for key in ("total_mass", "linear_momentum", "center_of_mass_motion"):
        assert claims[key]["verdict"] == "pass"


def _undamped_histories(omega, velocity, steps, dt, frequency_scale):
    histories = []
    for refinement in (1, 2, 4):
        time = np.arange(steps * refinement + 1) * dt / refinement
        phase = (
            frequency_scale
            * 2
            * atan(omega * dt / (2 * refinement))
            * np.arange(len(time))
        )
        u = velocity / omega * np.sin(phase)
        v = velocity * np.cos(phase)
        histories.append((time, np.array([u, v, -(omega**2) * u])[:, None, :]))
    return histories


def test_phase_and_refinement_detect_error_with_conserved_energy():
    omega, velocity, steps = 2, 0.5, 48
    dt = 4 * pi / (steps * omega)
    correct = _undamped_histories(omega, velocity, steps, dt, 1.0)
    exact_claims = _undamped_claims(correct, 1, omega**2, velocity, steps, dt)
    assert all(claim["verdict"] == "pass" for claim in exact_claims.values())

    shifted = _undamped_histories(omega, velocity, steps, dt, 1.1)
    claims = _undamped_claims(shifted, 1, omega**2, velocity, steps, dt)
    assert claims["energy_conservation"]["verdict"] == "pass"
    assert claims["newmark_phase"]["verdict"] == "contradicted"
    assert claims["second_order_time_refinement"]["verdict"] == "contradicted"


def test_damping_claims_detect_a_missing_rayleigh_term():
    mass, stiffness, damping, velocity, dt = 2, 9, 0.8, -0.7, 0.05
    # The damped poles map through the trapezoidal rule independently in
    # complex form. Initial displacement is zero and initial velocity is signed.
    decay = damping / (2 * mass)
    frequency = sqrt(stiffness / mass - decay**2)
    pole = complex(-decay, frequency)
    root = (1 + dt * pole / 2) / (1 - dt * pole / 2)
    powers = root ** np.arange(32)
    u = velocity / frequency * powers.imag
    v = velocity / frequency * (pole * powers).imag
    a = velocity / frequency * (pole**2 * powers).imag
    correct = np.array([u, v, a])[:, None, :]
    assert all(
        claim["verdict"] == "pass"
        for claim in _damped_claims(
            correct, mass, stiffness, damping, velocity, dt
        ).values()
    )

    _, wrong = _undamped_histories(sqrt(stiffness / mass), velocity, 31, dt, 1.0)[0]
    assert all(
        claim["verdict"] == "contradicted"
        for claim in _damped_claims(
            wrong, mass, stiffness, damping, velocity, dt
        ).values()
    )
