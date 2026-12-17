"""Check excitation loads and continuation from a committed domain."""

from math import atan, pi, sqrt

import numpy as np

from . import solver_council
from .dynamics import ANALYSIS, _history
from .properties import Experiment, check
from .runner import ProbeError

RESTART = ("analysis_restart", "cyclic_force_history", "load_equilibrium")
EXCITATION = (
    "equivalent_inertia_loading",
    "explicit_load_trajectory",
    "uniform_excitation_equilibrium",
)
SAMPLED = [
    Experiment(
        "elasticpp-analysis-restart",
        "uniaxialMaterial",
        "ElasticPP",
        RESTART,
        {
            "stiffness": 95.0,
            "yield_displacement": 0.03,
            "auxiliary_stiffness": 32.0,
            "split": 2,
        },
    ),
    *(
        Experiment(
            name,
            "element",
            family,
            EXCITATION,
            {"length": 2.0, "density": 3.0, "axial_rigidity": 90.0, "ramp": 0.8},
        )
        for name, family in (
            ("truss2-excitation-equivalence", "Truss2"),
            ("corottruss2-excitation-equivalence", "CorotTruss2"),
        )
    ),
]
TWO_BARS = (
    "joint_equilibrium",
    "three_step_force",
    "split_step_force",
    "unloading_subdivision",
)
CASES = [
    *SAMPLED,
    Experiment(
        "hardening-two-bars",
        "uniaxialMaterial",
        "Hardening",
        TWO_BARS,
        {name: solver_council.targets(name) for name in ("three", "split")},
    ),
]


def _two_bars(runner, three, split):
    def observe(targets):
        row = runner.tcl(solver_council.tcl(targets))
        end, joint, left, right = np.asarray(row).reshape(len(targets), 4).T
        if not np.allclose(end, targets, atol=1e-12, rtol=0):
            raise ProbeError("Two-bar model missed a prescribed displacement")
        # Both unit bars carry the same force. The right bar is elastic.
        return right, np.stack([left - right, 1000 * (end - joint) - right])

    coarse, residual = observe(three)
    refined, split_residual = observe(split)
    balance = np.hstack([residual, split_residual])
    return {
        "joint_equilibrium": check(balance, np.zeros_like(balance)),
        "three_step_force": check(coarse, solver_council.expected_forces(three)),
        "split_step_force": check(refined, solver_council.expected_forces(split)),
        "unloading_subdivision": check(coarse, refined[[0, 2, 3]]),
    }


def _plastic_force(displacements, stiffness, yield_displacement):
    plastic = 0.0
    forces = []
    for u in displacements:
        elastic = np.clip(u - plastic, -yield_displacement, yield_displacement)
        plastic = u - elastic
        forces.append(stiffness * elastic)
    return np.asarray(forces)


def _restart_claims(continuous, restarted, targets, stiffness, yield_u, auxiliary):
    measured_u, measured_force, measured_load = restarted.T
    return {
        "analysis_restart": check(restarted, continuous),
        "cyclic_force_history": check(
            measured_force, _plastic_force(targets, stiffness, yield_u)
        ),
        "load_equilibrium": check(
            np.stack([measured_u, measured_load - measured_force]),
            np.stack([targets, auxiliary * targets]),
        ),
    }


def _restart(runner, *, stiffness, yield_displacement, auxiliary_stiffness, split):
    targets = yield_displacement * np.array(
        [0.6, 1.7, 1.2, 0.2, -1.8, -1.1, 0.4, 2.2, 1.7]
    )
    sequence = " ".join(str(u) for u in targets)
    model = f"""model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
uniaxialMaterial ElasticPP 1 {stiffness} {yield_displacement}
uniaxialMaterial Elastic 2 {auxiliary_stiffness}
element truss 1 1 2 1 1
element truss 2 1 2 1 2
timeSeries Linear 1
pattern Plain 1 1 {{load 2 1}}
proc startAnalysis {{}} {{
{ANALYSIS}integrator DisplacementControl 2 1 0.001
analysis Static
}}
startAnalysis
"""
    rows = []
    for at in (-1, split):
        script = (
            model
            + f"""set states {{}}
set step 0
foreach target {{{sequence}}} {{
    if {{$step == {at}}} {{
        wipeAnalysis
        startAnalysis
    }}
    set du [expr {{$target - [nodeDisp 2 1]}}]
    integrator DisplacementControl 2 1 $du
    if {{[analyze 1] != 0}} {{error "displacement step failed"}}
    lappend states [string trim [nodeDisp 2 1]] [string trim [eleForce 1 2]] [getTime %.17g]
    incr step
}}
puts "ROW $states"
"""
        )
        rows.append(np.asarray(runner.tcl(script)).reshape(len(targets), 3))
    return _restart_claims(
        *rows, targets, stiffness, yield_displacement, auxiliary_stiffness
    )


def _ramp_trajectory(steps, dt, omega, ramp):
    # u_p(t) = -ramp*t/omega^2 satisfies the forced equation. The residual
    # motion is homogeneous with initial velocity ramp/omega^2.
    step = np.arange(steps + 1)
    phase = step * 2 * atan(omega * dt / 2)
    u = -ramp * step * dt / omega**2 + ramp / omega**3 * np.sin(phase)
    v = ramp / omega**2 * (np.cos(phase) - 1)
    a = -ramp / omega * np.sin(phase)
    return np.array([u, v, a])


def _excitation_claims(uniform, explicit, time, mass, stiffness, ramp, dt):
    u, _, a = uniform
    target = _ramp_trajectory(len(time) - 1, dt, sqrt(stiffness / mass), ramp)
    return {
        "equivalent_inertia_loading": check(uniform, explicit),
        "explicit_load_trajectory": check(explicit, target),
        "uniform_excitation_equilibrium": check(
            mass * a + stiffness * u, -mass * ramp * time
        ),
    }


def _excitation(runner, family, *, length, density, axial_rigidity, ramp):
    mass = density * length / 2
    stiffness = axial_rigidity / length
    model = f"""model basic -ndm 2 -ndf 2
node 1 0 0
node 2 {length} 0
node 3 0 0
node 4 0 1
fix 1 1 1
fix 2 0 1
fix 3 1 1
fix 4 1 1
uniaxialMaterial Elastic 1 {axial_rigidity}
element {family} 1 1 2 3 4 1 1 -rho {density}
timeSeries Linear 1 -factor {ramp}
"""
    dt = pi / (14 * sqrt(stiffness / mass))
    uniform = "pattern UniformExcitation 1 1 -accel 1\n"
    explicit = f"pattern Plain 1 1 {{load 2 {-mass} 0}}\n"
    time, actual_state = _history(runner, model + uniform, "", (2,), 32, dt)
    _, explicit_state = _history(runner, model + explicit, "", (2,), 32, dt)
    return _excitation_claims(
        actual_state[:, 0], explicit_state[:, 0], time, mass, stiffness, ramp, dt
    )


def audit(case, runner):
    if case.properties == TWO_BARS:
        return _two_bars(runner, **case.parameters)
    if case.properties == RESTART:
        return _restart(runner, **case.parameters)
    if case.properties == EXCITATION:
        return _excitation(runner, case.family, **case.parameters)
    raise ProbeError(f"Unknown state experiment {case.name}")


def generate(rng, index):
    template = SAMPLED[index % len(SAMPLED)]
    parameters = {
        key: value * rng.uniform(0.75, 1.25)
        for key, value in template.parameters.items()
        if key != "split"
    }
    if template.properties == RESTART:
        parameters["split"] = rng.choice((2, 5, 8))
    return Experiment(
        f"state-{index}",
        template.kind,
        template.family,
        template.properties,
        parameters,
    )
