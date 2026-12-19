"""Angular momentum under a central elastic force, with a fixed pivot."""

import numpy as np

from .dynamics import ANALYSIS
from .properties import Experiment, check

PROPERTIES = (
    "central_force",
    "discrete_angular_momentum",
    "angular_momentum_refinement",
)
CASES = [
    Experiment(
        "rotating-mass",
        "element",
        "corotTruss",
        PROPERTIES,
        {"mass": 2.0, "speed": 1.0, "stiffness": 80.0},
    )
]


def generate(rng, index):
    return Experiment(
        f"rotation-{index}",
        "element",
        "corotTruss",
        PROPERTIES,
        {
            "mass": rng.uniform(1.8, 2.2),
            "speed": rng.uniform(0.8, 1.2),
            "stiffness": rng.uniform(75, 85),
        },
    )


def deck(n, mass, speed, stiffness):
    return f"""model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
mass 2 {mass} {mass}
uniaxialMaterial Elastic 1 {stiffness}
element corotTruss 1 1 2 1 1
setNodeVel 2 2 {speed} -commit
{ANALYSIS}integrator Newmark 0.5 0.25
analysis Transient
set out {{}}
for {{set i 0}} {{$i < {n}}} {{incr i}} {{
 if {{[analyze 1 {1 / n:.17g}] != 0}} {{error "rotation step failed"}}
 lappend out [nodeDisp 2 1] [nodeDisp 2 2] [nodeVel 2 1] [nodeVel 2 2] [nodeAccel 2 1] [nodeAccel 2 2]
}}
puts "ROW [join $out]"
"""


def measures(row, n, mass, speed, stiffness):
    x, y, vx, vy, ax, ay = np.asarray(row).reshape(n, 6).T
    x = x + 1
    radius = np.hypot(x, y)
    if np.min(radius) <= 0 or np.max(abs(y)) < 0.1:
        raise ValueError("Expected a rotating mass with nonzero radius")
    force_factor = stiffness * (1 - radius) / radius
    imbalance = np.array([mass * ax - force_factor * x, mass * ay - force_factor * y])
    momentum = mass * (x * vy - y * vx)
    # For central acceleration, r cross a vanishes at each endpoint.
    # The two trapezoidal update equations then give exactly
    # delta(r cross v) = dt²/4 delta(a cross v).
    corrected = momentum - mass * (ax * vy - ay * vx) / (4 * n**2)
    return (
        np.max(abs(imbalance)),
        np.max(abs(corrected - mass * speed)),
        np.max(abs(momentum / (mass * speed) - 1)),
    )


def audit(case, runner):
    errors = np.asarray(
        [
            measures(runner.tcl(deck(n, **case.parameters)), n, **case.parameters)
            for n in (24, 48, 96)
        ]
    )
    force, modified, physical = errors.T
    if min(physical) <= 1e-12:
        refinement = {
            "verdict": "inconclusive",
            "reason": "Angular momentum errors near roundoff",
        }
    else:
        refinement = check(physical[:-1] / physical[1:], [4, 4], atol=0.08)
    return {
        "central_force": check(force, np.zeros(3)),
        "discrete_angular_momentum": check(modified, np.zeros(3)),
        "angular_momentum_refinement": {
            **refinement,
            "relative_errors": physical.tolist(),
        },
    }
