"""Independent equilibrium and kinematic checks for planar trusses."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, sin
from random import Random

import numpy as np

from .properties import Experiment, check
from .runner import ProbeError, Runner


@dataclass(frozen=True)
class Truss:
    # The first two points are fixed anchors. Each bar ends at the third point.
    points: np.ndarray
    areas: np.ndarray
    moduli: np.ndarray

    def geometry(self) -> tuple[np.ndarray, np.ndarray]:
        edges = self.points[2] - self.points[:2]
        lengths = np.linalg.norm(edges, axis=1)
        return edges / lengths[:, None], lengths

    def stiffness(self) -> np.ndarray:
        _, lengths = self.geometry()
        return self.moduli * self.areas / lengths

    def transform(self, rotation: np.ndarray, offset: np.ndarray) -> Truss:
        return replace(self, points=self.points @ rotation.T + offset)

    def scale_units(self, length: float, force: float) -> Truss:
        return Truss(
            self.points * length,
            self.areas * length**2,
            self.moduli * force / length**2,
        )


@dataclass(frozen=True)
class Response:
    displacement: np.ndarray
    reactions: np.ndarray
    axial: np.ndarray

    @classmethod
    def read(cls, row: list[float]) -> Response:
        if len(row) != 8:
            raise ProbeError(f"Expected eight truss quantities, got {len(row)}")
        values = np.array(row)
        return cls(values[:2], values[2:6].reshape(2, 2), values[6:8])

    def vector(self) -> np.ndarray:
        return np.concatenate((self.displacement, self.reactions.ravel(), self.axial))


DEFAULT_MODEL = {
    "points": [[-1.3, 0.2], [2.7, -0.6], [0.2, 2.1]],
    "areas": [0.7, 1.3],
    "moduli": [2100.0, 900.0],
}
DEFAULT_LOADS = {"load": [7.0, -12.0], "dual_load": [-4.0, -6.0]}
STATIC_PROPERTIES = (
    "analytical_displacement",
    "analytical_reactions",
    "analytical_axial_forces",
    "force_balance",
    "moment_balance",
    "reciprocity",
    "superposition",
    "virtual_work",
    "unit_invariance",
    "coordinate_rotation",
    "node_renumbering",
    "element_ordering",
    "solver_agreement",
    "constraint_equivalence",
    "assembled_stiffness",
    "stiffness_symmetry",
    "rigid_body_nullspace",
    "nullity",
    "nonnegative_strain_energy",
)

CASES = [
    Experiment(
        "truss-statics",
        "element",
        "truss",
        STATIC_PROPERTIES,
        DEFAULT_MODEL | DEFAULT_LOADS,
    ),
    Experiment(
        "truss-rigid-motion",
        "element",
        "truss",
        ("rigid_translation", "infinitesimal_rotation", "finite_rotation_projection"),
        DEFAULT_MODEL | {"angle": 0.61, "translation": [1.6, -0.7]},
    ),
    Experiment(
        "corot-truss-rigid-motion",
        "element",
        "corotTruss",
        ("rigid_translation", "finite_rotation_objectivity"),
        DEFAULT_MODEL | {"angle": 0.61, "translation": [1.6, -0.7]},
    ),
]


def generate(rng: Random, index: int) -> Experiment:
    # Separate the anchors and keep the apex off their line to avoid mechanisms.
    params = {
        "points": [
            [rng.uniform(-3, -1.3), rng.uniform(-0.8, 0.4)],
            [rng.uniform(1.4, 4), rng.uniform(-0.9, 0.3)],
            [rng.uniform(-0.8, 0.8), rng.uniform(1.3, 3.1)],
        ],
        "areas": [rng.uniform(0.4, 1.1), rng.uniform(1.2, 2.5)],
        "moduli": [rng.uniform(1400, 3100), rng.uniform(600, 1300)],
        "load": [rng.uniform(3, 12), rng.uniform(-15, -5)],
        "dual_load": [rng.uniform(-10, -2), rng.uniform(-8, -1)],
    }
    return Experiment(f"statics-{index}", "element", "truss", STATIC_PROPERTIES, params)


def rotation(angle: float) -> np.ndarray:
    c, s = cos(angle), sin(angle)
    return np.array([[c, -s], [s, c]])


def analytical(model: Truss, load: np.ndarray) -> Response:
    """Solve joint equilibrium, then recover displacements from bar extensions."""
    directions, _ = model.geometry()
    # At the apex, each tensile bar contributes -N*n. The support reactions
    # are the opposite of the force exerted by each bar on its anchor.
    axial = np.linalg.solve(directions.T, load)
    displacement = np.linalg.solve(directions, axial / model.stiffness())
    return Response(displacement, -axial[:, None] * directions, axial)


def force_and_moment(
    model: Truss, load: np.ndarray, response: Response
) -> tuple[np.ndarray, float]:
    forces = np.vstack((response.reactions, load))
    # Moment about a shifted origin exercises both nonzero coordinate components.
    arms = model.points - np.array([0.31, -0.27])
    moment = arms[:, 0] @ forces[:, 1] - arms[:, 1] @ forces[:, 0]
    return forces.sum(axis=0), float(moment)


def _args(values) -> str:
    return " ".join(f"{value:.17g}" for value in values)


def _node(tag: int, point: np.ndarray) -> str:
    return f"node {tag} {_args(point)}"


def _bars(
    model: Truss,
    anchors: tuple[int, int],
    ends: tuple[int, int],
    family: str,
    element_tags: tuple[int, int] = (1, 2),
    order: tuple[int, int] = (0, 1),
) -> list[str]:
    bars = []
    for i in order:
        material = i + 1
        bars.extend(
            (
                f"uniaxialMaterial Elastic {material} {model.moduli[i]:.17g}",
                (
                    f"element {family} {element_tags[i]} {anchors[i]} {ends[i]} "
                    f"{model.areas[i]:.17g} {material}"
                ),
            )
        )
    return bars


def _analysis(handler: str, system: str, numberer: str) -> list[str]:
    return [
        f"constraints {handler}",
        f"numberer {numberer}",
        f"system {system}",
        "integrator LoadControl 1.0",
        "algorithm Newton",
        "test NormDispIncr 1.0e-12 20",
        "analysis Static",
        'if {[analyze 1] != 0} {error "Truss static solve failed"}',
    ]


def _script(lines: list[str], fields: list[str]) -> str:
    # Use explicit precision and a fixed physical observation order across decks.
    formats = " ".join(["%.17g"] * len(fields))
    report = f'puts [format "ROW {formats}" {" ".join(fields)}]'
    return "\n".join(["wipe", "model BasicBuilder -ndm 2 -ndf 2", *lines, report, ""])


def static_deck(
    model: Truss,
    load: np.ndarray,
    *,
    tags: tuple[int, int, int] = (1, 2, 3),
    reverse_elements: bool = False,
    system: str = "BandGeneral",
    numberer: str = "Plain",
    tie_apex: bool = False,
) -> str:
    first, second, apex = tags
    duplicate = max(tags) + 1
    nodes = [_node(tag, point) for tag, point in zip(tags, model.points)]
    fixities = [f"fix {first} 1 1", f"fix {second} 1 1"]
    pattern = [f"load {apex} {_args(load)}"]
    end = apex
    if tie_apex:
        nodes.extend(
            (_node(duplicate, model.points[2]), f"equalDOF {apex} {duplicate} 1 2")
        )
        # The retained and constrained nodes both receive a share of the force.
        pattern = [
            f"load {apex} {_args(0.37 * load)}",
            f"load {duplicate} {_args(0.63 * load)}",
        ]
        end = duplicate
    # Reverse both insertion and tag order so tag-sorted domains exercise it too.
    element_tags = (2, 1) if reverse_elements else (1, 2)
    order = (1, 0) if reverse_elements else (0, 1)
    bars = _bars(model, (first, second), (apex, end), "truss", element_tags, order)
    lines = [
        *nodes,
        *fixities,
        *bars,
        "timeSeries Linear 1",
        "pattern Plain 1 1 {",
        *pattern,
        "}",
        *_analysis("Transformation" if tie_apex else "Plain", system, numberer),
        "reactions",
    ]
    fields = (
        [f"[nodeDisp {apex} {dof}]" for dof in (1, 2)]
        + [f"[nodeReaction {tag} {dof}]" for tag in (first, second) for dof in (1, 2)]
        + [f"[eleResponse {tag} axialForce]" for tag in element_tags]
    )
    if tie_apex:
        fields.extend(f"[nodeDisp {duplicate} {dof}]" for dof in (1, 2))
    return _script(lines, fields)


def motion_deck(model: Truss, motion: np.ndarray, family: str) -> str:
    tags = (1, 2, 3)
    nodes = [_node(tag, point) for tag, point in zip(tags, model.points)]
    sp = [
        f"sp {tag} {dof} {value:.17g}"
        for tag, values in zip(tags, motion)
        for dof, value in enumerate(values, 1)
    ]
    lines = [
        *nodes,
        *_bars(model, (1, 2), (3, 3), family),
        "timeSeries Linear 1",
        "pattern Plain 1 1 {",
        *sp,
        "}",
        *_analysis("Lagrange", "BandGeneral", "Plain"),
    ]
    fields = [f"[nodeDisp {tag} {dof}]" for tag in tags for dof in (1, 2)]
    fields.extend(f"[eleResponse {tag} axialForce]" for tag in (1, 2))
    return _script(lines, fields)


def _audit_motion(case: Experiment, model: Truss, runner: Runner) -> dict:
    params = case.parameters
    angle = params["angle"]
    translation = np.broadcast_to(params["translation"], model.points.shape)
    finite = model.transform(rotation(angle), np.zeros(2)).points - model.points
    zero_force = np.zeros(2)

    def observe(motion, axial):
        row = runner.tcl(motion_deck(model, motion, case.family))
        return check(row, np.concatenate((motion.ravel(), axial)))

    claims = {"rigid_translation": observe(translation, zero_force)}
    if case.family == "corotTruss":
        claims["finite_rotation_objectivity"] = observe(
            finite + translation, zero_force
        )
    else:
        # The first-order rotation field is perpendicular to every original bar.
        infinitesimal = 1.0e-3 * (model.points @ np.array([[0, 1], [-1, 0]]))
        claims["infinitesimal_rotation"] = observe(infinitesimal, zero_force)
        # Projecting the exact finite rotation on an undeformed bar gives
        # engineering strain cos(angle)-1, irrespective of its orientation.
        projected = model.areas * model.moduli * (cos(angle) - 1)
        claims["finite_rotation_projection"] = observe(finite + translation, projected)
    return claims


def _free_triangle(model, runner):
    # Close the two-bar structure with a third bar and remove both supports.
    # Add a known identity mass to make the observed system invertible.
    lines = [
        "model basic -ndm 2 -ndf 2",
        *(_node(i, point) for i, point in enumerate(model.points, 1)),
        *(f"mass {i} 1 1" for i in (1, 2, 3)),
        *_bars(model, (1, 2), (3, 3), "truss"),
        f"element truss 3 1 2 {model.areas[0]:.17g} 1",
        "constraints Plain",
        "numberer Plain",
        "system FullGeneral",
        "algorithm Linear",
        "integrator GimmeMCK 1 0 1",
        "analysis Transient",
        'if {[analyze 1 0] != 0} {error "free triangle assembly failed"}',
        'puts "ROW [printA -ret]"',
    ]
    k = np.asarray(runner.tcl("\n".join(lines) + "\n")).reshape(6, 6) - np.eye(6)
    return _triangle_claims(model, k)


def _triangle_claims(model, k):
    exact = np.zeros_like(k)
    for i, j, material in [(0, 2, 0), (1, 2, 1), (0, 1, 0)]:
        vector = model.points[j] - model.points[i]
        length = np.linalg.norm(vector)
        b = np.zeros((3, 2))
        b[i], b[j] = -vector / length, vector / length
        exact += (model.moduli[material] * model.areas[material] / length) * np.outer(
            b, b
        )

    # Normalize by the predicted stiffness scale before comparing to zero.
    scale = np.linalg.norm(exact, ord=2)
    translations = np.tile(np.eye(2), (3, 1))
    spin = (model.points @ np.array([[0, 1], [-1, 0]])).ravel()
    rigid = np.column_stack((translations, spin / np.linalg.norm(spin)))
    symmetric = (k + k.T) / (2 * scale)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    tolerance = 1e-9
    return {
        "assembled_stiffness": check(k / scale, exact / scale),
        "stiffness_symmetry": check(k / scale, k.T / scale),
        "rigid_body_nullspace": check(k @ rigid / scale, np.zeros((6, 3))),
        "nullity": check(
            np.count_nonzero(np.linalg.svd(k / scale, compute_uv=False) < tolerance), 3
        ),
        "nonnegative_strain_energy": {
            **check(min(0, eigenvalues[0]), 0, atol=tolerance),
            "scaled_eigenvalues": eigenvalues.tolist(),
        },
    }


def _static_claims(
    model: Truss,
    load: np.ndarray,
    dual_load: np.ndarray,
    primary: Response,
    dual: Response,
    combined: Response,
) -> dict:
    expected = analytical(model, load)
    force, moment = force_and_moment(model, load, primary)
    directions, _ = model.geometry()
    # The dual displacement supplies a kinematically admissible test field.
    # For fixed anchors its two axial virtual extensions are n_i · u_dual.
    internal_work = primary.axial @ (directions @ dual.displacement)
    return {
        "analytical_displacement": check(primary.displacement, expected.displacement),
        "analytical_reactions": check(primary.reactions, expected.reactions),
        "analytical_axial_forces": check(primary.axial, expected.axial),
        "force_balance": check(force, np.zeros(2)),
        "moment_balance": check(moment, 0.0),
        "reciprocity": check(
            load @ dual.displacement, dual_load @ primary.displacement
        ),
        "superposition": check(combined.vector(), primary.vector() + dual.vector()),
        "virtual_work": check(internal_work, load @ dual.displacement),
    }


def audit(case: Experiment, runner: Runner) -> dict:
    params = case.parameters
    model = Truss(*(np.asarray(params[key]) for key in ("points", "areas", "moduli")))
    if "rigid_translation" in case.properties:
        return _audit_motion(case, model, runner)

    load, dual_load = (np.asarray(params[key]) for key in ("load", "dual_load"))

    def observe(geometry: Truss, force: np.ndarray, **options) -> Response:
        return Response.read(runner.tcl(static_deck(geometry, force, **options)))

    primary = observe(model, load)
    dual = observe(model, dual_load)
    combined = observe(model, load + dual_load)
    claims = _static_claims(model, load, dual_load, primary, dual, combined)
    length, force = 1000.0, 0.001
    scaled = observe(model.scale_units(length, force), load * force)
    claims["unit_invariance"] = check(
        Response(
            scaled.displacement / length, scaled.reactions / force, scaled.axial / force
        ).vector(),
        primary.vector(),
    )

    basis = rotation(0.73)
    rotated = observe(model.transform(basis, np.array([-2.5, 1.7])), basis @ load)
    claims["coordinate_rotation"] = check(
        rotated.vector(),
        Response(
            basis @ primary.displacement, primary.reactions @ basis.T, primary.axial
        ).vector(),
    )
    claims["node_renumbering"] = check(
        observe(model, load, tags=(40, 5, 13), numberer="RCM").vector(),
        primary.vector(),
    )
    claims["element_ordering"] = check(
        observe(model, load, reverse_elements=True).vector(), primary.vector()
    )
    claims["solver_agreement"] = check(
        observe(model, load, system="ProfileSPD").vector(), primary.vector()
    )
    tied = runner.tcl(static_deck(model, load, tie_apex=True))
    claims["constraint_equivalence"] = check(
        tied, np.concatenate((primary.vector(), primary.displacement))
    )
    claims.update(_free_triangle(model, runner))
    return claims
