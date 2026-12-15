"""Analytic modal and transient checks on linear axial trusses."""

from math import atan, pi, sqrt

import numpy as np

from .properties import Experiment, check
from .runner import ProbeError

MODAL = (
    "eigenvalues",
    "generalized_eigen_residual",
    "modal_orthogonality",
    "modal_mass_normalization",
    "modal_completeness",
)
MASS = ("mass_operator", "total_mass", "linear_momentum", "center_of_mass_motion")
UNDAMPED = (
    "time_grid",
    "energy_conservation",
    "newmark_phase",
    "second_order_time_refinement",
)
DAMPED = ("rayleigh_equilibrium", "damping_work", "damped_trajectory")
CASES = [
    Experiment(
        "consistent-mass-modes",
        "element",
        "truss",
        MODAL,
        {
            "length": 2.0,
            "density": 3.0,
            "axial_rigidity": 48.0,
            "left": 7.0,
            "right": 19.0,
        },
    ),
    Experiment(
        "consistent-mass-momentum",
        "element",
        "truss",
        MASS,
        {"length": 2.5, "density": 4.0, "axial_rigidity": 60.0, "velocity": 0.6},
    ),
    Experiment(
        "newmark-free-oscillator",
        "element",
        "truss",
        UNDAMPED,
        {"mass": 1.6, "stiffness": 12.5, "velocity": 0.8, "alpha": 0.0, "beta": 0.0},
    ),
    Experiment(
        "newmark-rayleigh-oscillator",
        "element",
        "truss",
        DAMPED,
        {"mass": 2.5, "stiffness": 24.0, "velocity": -0.7, "alpha": 0.35, "beta": 0.07},
    ),
]

MODEL = "model basic -ndm 1 -ndf 1\n"
ANALYSIS = """constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr 1e-11 10
algorithm Newton
"""


def _bar(length, density, axial_rigidity):
    return f"""{MODEL}node 1 0
node 2 {length}
uniaxialMaterial Elastic 1 {axial_rigidity}
element truss 1 1 2 1 1 -rho {density} -cMass 1
"""


def _operators(length, density, axial_rigidity):
    # Integrals of the products of the two linear shape functions.
    mass = density * length / 6 * np.array([[2, 1], [1, 2]])
    stiffness = axial_rigidity / length * np.array([[1, -1], [-1, 1]])
    return mass, stiffness


def _modal_claims(values, vectors, mass, stiffness):
    # Transform the symmetric definite pencil to a standard symmetric problem.
    factor = np.linalg.cholesky(mass)
    left = np.linalg.solve(factor, stiffness)
    expected_values = np.linalg.eigvalsh(np.linalg.solve(factor, left.T).T)
    gram = vectors.T @ mass @ vectors
    norms = np.sqrt(np.diag(gram))
    directions = vectors / np.where(norms > 0, norms, 1)
    overlaps = directions.T @ mass @ directions
    whitened = factor.T @ directions
    return {
        "eigenvalues": check(np.sort(values), expected_values),
        "generalized_eigen_residual": check(
            stiffness @ directions, (mass @ directions) * values
        ),
        "modal_orthogonality": check(
            overlaps[np.triu_indices_from(overlaps, k=1)], [0]
        ),
        "modal_mass_normalization": check(np.diag(gram), np.ones(len(values))),
        "modal_completeness": check(whitened @ whitened.T, np.eye(len(values))),
    }


def _modal(runner, *, length, density, axial_rigidity, left, right):
    script = (
        _bar(length, density, axial_rigidity)
        + f"""node 3 -1
node 4 {length + 1}
fix 3 1
fix 4 1
uniaxialMaterial Elastic 2 {left}
uniaxialMaterial Elastic 3 {right}
element truss 2 3 1 1 2
element truss 3 2 4 1 3
constraints Plain
numberer Plain
set values [eigen -fullGenLapack 2]
puts "ROW $values [nodeEigenvector 1 1 1] [nodeEigenvector 1 2 1] [nodeEigenvector 2 1 1] [nodeEigenvector 2 2 1]"
"""
    )
    row = runner.tcl(script)
    values, vectors = np.asarray(row[:2]), np.asarray(row[2:]).reshape(2, 2)
    mass, stiffness = _operators(length, density, axial_rigidity)
    return _modal_claims(values, vectors, mass, stiffness + np.diag([left, right]))


def _history(runner, model, initial_conditions, nodes, steps, dt):
    responses = " ".join(
        f"[string trim [{query} {node} 1]]"
        for query in ("nodeDisp", "nodeVel", "nodeAccel")
        for node in nodes
    )
    script = (
        model
        + initial_conditions
        + ANALYSIS
        + f"""integrator Newmark 0.5 0.25
analysis Transient
set states [list [getTime %.17g] {responses}]
for {{set i 0}} {{$i < {steps}}} {{incr i}} {{
    if {{[analyze 1 {dt:.17g}] != 0}} {{error "transient step failed"}}
    lappend states [getTime %.17g] {responses}
}}
puts "ROW $states"
"""
    )
    time, *states = (
        np.asarray(runner.tcl(script)).reshape(steps + 1, 1 + 3 * len(nodes)).T
    )
    return time, np.asarray(states).reshape(3, len(nodes), steps + 1)


def _momentum_claims(
    observed_mass, mass, time, displacement, velocity, initial_velocity, total
):
    translation = np.ones(2)
    # Use the continuum mass so an erroneous assembled operator cannot validate itself.
    momentum = translation @ mass @ velocity
    initial_momentum = translation @ mass @ initial_velocity
    center_motion = translation @ mass @ displacement / total
    return {
        "mass_operator": check(observed_mass, mass),
        "total_mass": check(translation @ observed_mass @ translation, total),
        "linear_momentum": check(momentum, np.full_like(time, initial_momentum)),
        "center_of_mass_motion": check(center_motion, time * initial_momentum / total),
    }


def _mass(runner, *, length, density, axial_rigidity, velocity):
    model = _bar(length, density, axial_rigidity)
    row = runner.tcl(
        model
        + ANALYSIS
        + """integrator GimmeMCK 1 0 0
analysis Transient
if {[analyze 1 0] != 0} {error "mass assembly failed"}
puts "ROW [printA -ret]"
"""
    )
    observed = np.asarray(row).reshape(2, 2)
    mass, _ = _operators(length, density, axial_rigidity)
    initial_velocity = [velocity, -0.35 * velocity]
    conditions = "".join(
        f"setNodeVel {node} 1 {value:.17g} -commit\n"
        for node, value in enumerate(initial_velocity, 1)
    )
    omega = sqrt(12 * axial_rigidity / (density * length**2))
    time, (u, v, _) = _history(runner, model, conditions, (1, 2), 32, pi / (8 * omega))
    return _momentum_claims(
        observed, mass, time, u, v, initial_velocity, density * length
    )


def _oscillator_model(mass, stiffness, alpha, beta):
    return f"""{MODEL}node 1 0
node 2 1
fix 1 1
mass 2 {mass}
uniaxialMaterial Elastic 1 {stiffness}
element truss 1 1 2 1 1 -doRayleigh 1
rayleigh {alpha} {beta} 0 0
"""


def _state_error(time, state, omega, velocity):
    u, v, _ = state[:, 0, :]
    exact = np.array([np.sin(omega * time), np.cos(omega * time)])
    measured = np.array([u * omega / velocity, v / velocity])
    return np.sqrt(np.mean((measured - exact) ** 2))


def _undamped_claims(histories, mass, stiffness, velocity, steps, dt):
    omega = sqrt(stiffness / mass)
    time, state = histories[0]
    u, v, _ = state[:, 0, :]
    energy = (mass * v**2 + stiffness * u**2) / 2
    # The trapezoidal rule rotates the scaled phase plane by this angle per step.
    step = np.arange(steps + 1)
    phase = np.unwrap(np.arctan2(omega * u / velocity, v / velocity))
    target_phase = step * 2 * atan(omega * dt / 2)
    errors = np.array([_state_error(t, x, omega, velocity) for t, x in histories])
    # A factor of two in step size gives a factor of four in error, to O(dt^2).
    # The floors require resolved phase errors over this fixed, small step range.
    ratios = errors[:-1] / np.maximum(errors[1:], 1e-15)
    return {
        "time_grid": check(
            np.concatenate([t for t, _ in histories]),
            np.concatenate([np.arange(steps * r + 1) * dt / r for r in (1, 2, 4)]),
        ),
        "energy_conservation": check(
            energy, np.full_like(time, mass * velocity**2 / 2)
        ),
        "newmark_phase": check(phase, target_phase),
        "second_order_time_refinement": check(ratios, [4, 4], atol=0.08, rtol=0),
    }


def _undamped(runner, *, mass, stiffness, velocity, alpha, beta):
    model = _oscillator_model(mass, stiffness, alpha, beta)
    conditions = f"setNodeVel 2 1 {velocity} -commit\n"
    steps, dt = 48, 4 * pi / (48 * sqrt(stiffness / mass))
    histories = [
        _history(runner, model, conditions, (2,), steps * r, dt / r) for r in (1, 2, 4)
    ]
    return _undamped_claims(histories, mass, stiffness, velocity, steps, dt)


def _damped_claims(state, mass, stiffness, damping, velocity, dt):
    u, v, a = state[:, 0, :]
    force = mass * a + damping * v + stiffness * u
    energy = (mass * v**2 + stiffness * u**2) / 2
    damping_work = damping * dt * ((v[1:] + v[:-1]) / 2) ** 2
    # Average acceleration Newmark is the trapezoidal method in (u, v).
    generator = np.array([[0, 1], [-stiffness / mass, -damping / mass]])
    half = dt / 2 * generator
    advance = np.linalg.solve(np.eye(2) - half, np.eye(2) + half)
    target = np.stack(
        [np.linalg.matrix_power(advance, i) @ [0, velocity] for i in range(len(u))],
        axis=1,
    )
    return {
        "rayleigh_equilibrium": check(force, np.zeros_like(force)),
        "damping_work": check(energy[:-1] - energy[1:], damping_work),
        "damped_trajectory": check([u, v], target),
    }


def _damped(runner, *, mass, stiffness, velocity, alpha, beta):
    model = _oscillator_model(mass, stiffness, alpha, beta)
    damping = alpha * mass + beta * stiffness
    conditions = (
        f"setNodeVel 2 1 {velocity} -commit\n"
        f"setNodeAccel 2 1 {-damping * velocity / mass:.17g} -commit\n"
    )
    dt = pi / (20 * sqrt(stiffness / mass))
    _, state = _history(runner, model, conditions, (2,), 64, dt)
    return _damped_claims(state, mass, stiffness, damping, velocity, dt)


def audit(case, runner):
    for properties, driver in (
        (MODAL, _modal),
        (MASS, _mass),
        (UNDAMPED, _undamped),
        (DAMPED, _damped),
    ):
        if case.properties == properties:
            return driver(runner, **case.parameters)
    raise ProbeError(f"Unknown dynamics experiment {case.name}")


def generate(rng, index):
    template = CASES[index % len(CASES)]
    parameters = {
        key: value * rng.uniform(0.7, 1.3) for key, value in template.parameters.items()
    }
    return Experiment(
        f"dynamics-{index}",
        template.kind,
        template.family,
        template.properties,
        parameters,
    )
