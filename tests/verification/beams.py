"""Euler–Bernoulli cantilever and one-DOF mass checks for 2D elastic beams."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin
from random import Random

import numpy as np

from .properties import Experiment, check
from .runner import ProbeError, Runner


@dataclass(frozen=True)
class Beam:
    length: float
    area: float
    modulus: float
    inertia: float

    def cantilever(self, axial: float, transverse: float) -> np.ndarray:
        """Return tip (u, v, theta) and support (Rx, Ry, M), all in local axes."""
        length = self.length
        ea = self.modulus * self.area
        ei = self.modulus * self.inertia
        return np.array(
            [
                axial * length**2 / (2 * ea),
                transverse * length**4 / (8 * ei),
                transverse * length**3 / (6 * ei),
                -axial * length,
                -transverse * length,
                -transverse * length**2 / 2,
            ]
        )

    def nodal_loads(
        self, axial: float, transverse: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate the linear axial and cubic Hermite bending shape functions."""
        length = self.length
        resultant = [axial * length / 2, transverse * length / 2]
        moment = transverse * length**2 / 12
        return np.array([*resultant, moment]), np.array([*resultant, -moment])

    def axial_eigenvalue(self, density: float, consistent: bool) -> float:
        # The test holds all DOFs fixed except the axial displacement at the tip.
        # Integrate the square of the free shape function x/L for consistent mass.
        modal_mass = density * self.length / (3 if consistent else 2)
        return (self.modulus * self.area / self.length) / modal_mass


MODEL = {"length": 3.25, "area": 0.42, "modulus": 31000.0, "inertia": 0.028}
LOAD = {"axial": 0.73, "transverse": -1.1, "angle": 0.41}
MASS = {"density": 2.8}
LOAD_PROPERTIES = (
    "analytical_displacement",
    "analytical_reactions",
    "nodal_load_displacement",
    "nodal_load_reactions",
    "load_equivalence",
    "coordinate_rotation",
    "element_reversal",
)
MASS_PROPERTIES = ("lumped_mass_eigenvalue", "consistent_mass_eigenvalue")

CASES = [
    Experiment(
        "elastic-beam-uniform-load",
        "element",
        "elasticBeamColumn",
        LOAD_PROPERTIES,
        MODEL | LOAD,
    ),
    Experiment(
        "elastic-force-beam-uniform-load",
        "element",
        "elasticForceBeamColumn",
        LOAD_PROPERTIES,
        MODEL | LOAD,
    ),
    Experiment(
        "elastic-beam-consistent-mass",
        "element",
        "elasticBeamColumn",
        MASS_PROPERTIES,
        MODEL | MASS,
    ),
    Experiment(
        "elastic-force-beam-consistent-mass",
        "element",
        "elasticForceBeamColumn",
        MASS_PROPERTIES,
        MODEL | MASS,
    ),
]


def generate(rng: Random, index: int) -> Experiment:
    template = CASES[index % len(CASES)]
    params = {
        "length": rng.uniform(1.8, 5.2),
        "area": rng.uniform(0.25, 0.9),
        "modulus": rng.uniform(17000, 50000),
        "inertia": rng.uniform(0.012, 0.08),
    }
    if template.properties == LOAD_PROPERTIES:
        params.update(
            axial=rng.uniform(0.2, 1.1),
            transverse=rng.uniform(-2.1, -0.4),
            angle=rng.uniform(0.18, 1.2),
        )
    else:
        params["density"] = rng.uniform(0.8, 5.1)
    return Experiment(
        f"beam-{index}", template.kind, template.family, template.properties, params
    )


def _element(beam: Beam, family: str, ends: tuple[int, int], options: str) -> str:
    i, j = ends
    if family == "elasticBeamColumn":
        return (
            f"element {family} 1 {i} {j} {beam.area:.17g} "
            f"{beam.modulus:.17g} {beam.inertia:.17g} 1{options}"
        )
    if family == "elasticForceBeamColumn":
        return (
            f"section Elastic 1 {beam.modulus:.17g} {beam.area:.17g} {beam.inertia:.17g}\n"
            f"element {family} 1 {i} {j} 3 1 1{options}"
        )
    raise ValueError(f"Unsupported elastic beam family {family}")


def _to_global(vector: np.ndarray, angle: float) -> np.ndarray:
    c, s = cos(angle), sin(angle)
    x, y, rz = vector
    return np.array([c * x - s * y, s * x + c * y, rz])


def load_deck(
    beam: Beam,
    family: str,
    axial: float,
    transverse: float,
    *,
    angle: float = 0.0,
    nodal: bool = False,
    reverse: bool = False,
) -> str:
    if nodal:
        endpoint_loads = beam.nodal_loads(axial, transverse)
        loads = "\n".join(
            f"    load {tag} "
            + " ".join(f"{value:.17g}" for value in _to_global(load, angle))
            for tag, load in enumerate(endpoint_loads, 1)
        )
    else:
        sign = -1 if reverse else 1
        loads = f"    eleLoad -ele 1 -type -beamUniform {sign * transverse:.17g} {sign * axial:.17g}"
    element = _element(beam, family, (2, 1) if reverse else (1, 2), "")
    return f"""wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 {beam.length * cos(angle):.17g} {beam.length * sin(angle):.17g}
fix 1 1 1 1
geomTransf Linear 1
{element}
timeSeries Linear 1
pattern Plain 1 1 {{
{loads}
}}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-12 20
algorithm Newton
integrator LoadControl 1.0
analysis Static
if {{[analyze 1] != 0}} {{error "Beam static solve failed"}}
reactions
puts [format "ROW %.17g %.17g %.17g %.17g %.17g %.17g" \
    [nodeDisp 2 1] [nodeDisp 2 2] [nodeDisp 2 3] \
    [nodeReaction 1 1] [nodeReaction 1 2] [nodeReaction 1 3]]
"""


def mass_deck(beam: Beam, family: str, density: float, consistent: bool) -> str:
    options = f" -mass {density:.17g}" + (" -cMass" if consistent else "")
    element = _element(beam, family, (1, 2), options)
    return f"""wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 {beam.length:.17g} 0
fix 1 1 1 1
fix 2 0 1 1
geomTransf Linear 1
{element}
puts [format "ROW %.17g" [eigen -fullGenLapack 1]]
"""


def audit(case: Experiment, runner: Runner) -> dict:
    params = case.parameters
    beam = Beam(*(params[key] for key in ("length", "area", "modulus", "inertia")))
    if "lumped_mass_eigenvalue" in case.properties:
        density = params["density"]
        return {
            name: check(
                runner.tcl(mass_deck(beam, case.family, density, consistent)),
                [beam.axial_eigenvalue(density, consistent)],
            )
            for name, consistent in zip(MASS_PROPERTIES, (False, True))
        }

    axial, transverse, angle = (params[key] for key in ("axial", "transverse", "angle"))

    def observe(**options):
        row = runner.tcl(load_deck(beam, case.family, axial, transverse, **options))
        if len(row) != 6:
            raise ProbeError(f"Expected six beam quantities, got {len(row)}")
        return np.array(row)

    expected = beam.cantilever(axial, transverse)
    primary = observe()
    nodal = observe(nodal=True)
    rotated = observe(angle=angle)
    reversed_beam = observe(reverse=True)
    return {
        "analytical_displacement": check(primary[:3], expected[:3]),
        "analytical_reactions": check(primary[3:], expected[3:]),
        "nodal_load_displacement": check(nodal[:3], expected[:3]),
        "nodal_load_reactions": check(nodal[3:], expected[3:]),
        "load_equivalence": check(primary, nodal),
        "coordinate_rotation": check(
            rotated,
            np.concatenate(
                (_to_global(primary[:3], angle), _to_global(primary[3:], angle))
            ),
        ),
        "element_reversal": check(reversed_beam, primary),
    }
