"""Initial force derivative of an elastic component beam with rigid joint offsets."""

from __future__ import annotations

from random import Random

import numpy as np

from .properties import Experiment, check
from .runner import ProbeError, Runner

PARAMETERS = {
    "end": [3.0, 4.0],
    "offsets": [0.2, 0.1, -0.3, 0.15],
    "area": 2.0,
    "modulus": 250.0,
    "inertia": 0.6,
    "hinges": [80.0, 110.0],
}
PROPERTIES = ("analytical_force_derivative", "reported_tangent")
CASES = [
    Experiment(
        "component-beam-corotational-control",
        "element",
        "componentElement2d",
        PROPERTIES,
        PARAMETERS | {"offsets": [0.0] * 4},
    ),
    Experiment(
        "component-beam-corotational-offsets",
        "element",
        "componentElement2d",
        PROPERTIES,
        PARAMETERS,
    ),
]


def generate(rng: Random, index: int) -> Experiment:
    params = PARAMETERS | {
        "end": [rng.uniform(2.4, 3.8), rng.uniform(3.2, 4.7)],
        "offsets": [
            rng.uniform(0.12, 0.37),
            rng.uniform(-0.15, 0.25),
            rng.uniform(-0.47, -0.17),
            rng.uniform(0.08, 0.29),
        ],
        "hinges": [rng.uniform(64, 96), rng.uniform(104, 145)],
    }
    return Experiment(
        f"offsets-{index}", "element", "componentElement2d", PROPERTIES, params
    )


def analytical(params: dict) -> np.ndarray:
    """Linearize at the unloaded configuration with the first node fixed."""
    ix, iy, jx, jy = params["offsets"]
    chord = np.array(params["end"]) + [jx - ix, jy - iy]
    length = np.linalg.norm(chord)
    c, s = chord / length
    # A rotating rigid arm adds theta * (-jy, jx) to the chord-end motion.
    tip = np.array([[1, 0, -jy], [0, 1, jx]])
    length_gradient = np.array([c, s]) @ tip
    angle_gradient = (np.array([-s, c]) @ tip) / length
    dof_map = np.array([length_gradient, -angle_gradient, [0, 0, 1] - angle_gradient])

    # The two hinge rotations add in series to the beam's end rotations.
    ei = params["modulus"] * params["inertia"]
    bending_flex = length / (6 * ei) * np.array([[2, -1], [-1, 2]])
    basic = np.zeros((3, 3))
    basic[0, 0] = params["modulus"] * params["area"] / length
    basic[1:, 1:] = np.linalg.inv(
        bending_flex + np.diag(1 / np.array(params["hinges"]))
    )
    return dof_map.T @ basic @ dof_map


def _numbers(values) -> str:
    return " ".join(f"{value:.17g}" for value in values)


def deck(params: dict, displacement: np.ndarray | None = None) -> str:
    area, modulus, inertia = (params[key] for key in ("area", "modulus", "inertia"))
    k_i, k_j = params["hinges"]
    pattern, handler, solver = "load 2 0 0 0", "Plain", "FullGeneral"
    report = 'puts "ROW [printA -ret]"'
    if displacement is not None:
        pattern = "\n".join(
            f"sp 2 {dof} {value:.17g}" for dof, value in enumerate(displacement, 1)
        )
        handler, solver = "Lagrange", "BandGeneral"
        report = 'puts "ROW [nodeDisp 2 1] [nodeDisp 2 2] [nodeDisp 2 3] [eleForce 1]"'
    return f"""wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 {_numbers(params["end"])}
fix 1 1 1 1
geomTransf Corotational 1 -jntOffset {_numbers(params["offsets"])}
uniaxialMaterial Elastic 11 {k_i:.17g}
uniaxialMaterial Elastic 12 {k_j:.17g}
element componentElement2d 1 1 2 {area:.17g} {modulus:.17g} {inertia:.17g} 1 11 12
timeSeries Linear 1
pattern Plain 1 1 {{
{pattern}
}}
constraints {handler}
numberer Plain
system {solver}
test NormDispIncr 1e-12 40
algorithm Newton
integrator LoadControl 1
analysis Static
if {{[analyze 1] != 0}} {{error "Offset beam solve failed"}}
{report}
"""


def audit(case: Experiment, runner: Runner) -> dict:
    params = case.parameters

    def read(script):
        row = runner.tcl(script)
        if len(row) != 9:
            raise ProbeError(f"Expected nine offset beam quantities, got {len(row)}")
        return np.array(row)

    def force(displacement):
        result = read(deck(params, displacement))
        if not np.allclose(result[:3], displacement, atol=1e-12, rtol=1e-8):
            raise ProbeError("Offset beam did not attain the requested displacement")
        return result[6:]

    def central(step):
        columns = [(force(x) - force(-x)) / (2 * step) for x in np.eye(3) * step]
        return np.column_stack(columns)

    reported = read(deck(params)).reshape(3, 3)
    coarse = central(4.0e-5)
    fine = central(2.0e-5)
    resolved = check(fine, coarse, atol=1e-6)
    derivative = fine + (fine - coarse) / 3
    analytical_claim = check(derivative, analytical(params), atol=1e-6)
    tangent_claim = check(reported, derivative, atol=1e-6)
    for claim in (analytical_claim, tangent_claim):
        claim["step_check"] = resolved
        if resolved["verdict"] != "pass":
            claim.update(
                verdict="inconclusive",
                reason="Central force differences changed between perturbation sizes.",
            )
    return {
        "analytical_force_derivative": analytical_claim,
        "reported_tangent": tangent_claim,
    }
