"""Section integration, virtual work, and two plane-material probes via elements."""

from math import cos, radians, sin

import numpy as np

from .properties import Experiment, check

FIBERS = (
    "section_stiffness",
    "section_resultants",
    "section_compliance",
    "virtual_work",
    "fiber_permutation",
    "fiber_subdivision",
)
REBAR = ("stress_projection", "projected_tangent", "force_derivative")
BULK = ("constrained_modulus", "axial_compliance")


CASES = [
    Experiment(
        "fiber-integration",
        "section",
        "Fiber",
        FIBERS,
        {
            "fibers": [[-1.2, 1.5, 700], [0.2, 0.75, 1800], [1.5, 1.1, 1100]],
            "load": [2.0, -3.0],
        },
    ),
    Experiment(
        "skew-rebar",
        "nDMaterial",
        "PlaneStressRebarMaterial",
        REBAR,
        {"angle": 30.0, "young": 1000.0},
    ),
    Experiment(
        "j2-elastic",
        "nDMaterial",
        "J2CyclicBoundingSurface",
        BULK,
        {"bulk": 120000.0, "shear": 40000.0},
    ),
]


def generate(rng, index):
    template = CASES[index % len(CASES)]
    if template.properties == FIBERS:
        parameters = {
            "fibers": [
                [
                    i + rng.uniform(-0.25, 0.25),
                    rng.uniform(0.5, 2),
                    rng.uniform(500, 2500),
                ]
                for i in range(-2, 3)
            ],
            "load": [rng.uniform(0.5, 4), rng.uniform(-4, -0.5)],
        }
    elif template.properties == REBAR:
        parameters = {"angle": rng.uniform(10, 65), "young": rng.uniform(500, 2500)}
    else:
        shear = rng.uniform(30000, 50000)
        parameters = {"bulk": shear * rng.uniform(1.5, 4), "shear": shear}
    return Experiment(
        f"sections-{index}",
        template.kind,
        template.family,
        template.properties,
        parameters,
    )


_ANALYSIS = """constraints Transformation
numberer Plain
system FullGeneral
algorithm Linear
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "linear probe failed"}
"""


def fiber_script(fibers, load):
    materials = "".join(
        f"uniaxialMaterial Elastic {i} {e:.17g}\n"
        for i, (_, _, e) in enumerate(fibers, 1)
    )
    points = "".join(
        f"fiber {y:.17g} 0 {a:.17g} {i}\n" for i, (y, a, _) in enumerate(fibers, 1)
    )
    return f"""model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 0
fix 1 1 1 1
fix 2 0 1 0
{materials}section Fiber 1 {{
{points}}}
element zeroLengthSection 1 1 2 1
timeSeries Linear 1
pattern Plain 1 1 {{load 2 {load[0]:.17g} 0 {load[1]:.17g}}}
{_ANALYSIS}puts "ROW [nodeDisp 2 1] [nodeDisp 2 3] [eleForce 1 4] [eleForce 1 6] [printA -ret]"
"""


def fiber_checks(runner, fibers, load):
    def observe(points):
        return np.array(runner.tcl(fiber_script(points, load))).reshape(8)

    y, area, young = np.asarray(fibers).T
    # The reference axis is the area centroid, independent of the moduli.
    b = np.column_stack((np.ones_like(y), np.average(y, weights=area) - y))
    stiffness = b.T @ np.diag(area * young) @ b
    base = observe(fibers)
    u, force = base[:2], base[2:4]
    stresses = young * (b @ u)
    virtual = np.array([0.7, -1.3])
    split = [[y, a / 2, e] for y, a, e in fibers for _ in range(2)]
    return {
        "section_stiffness": check(base[4:].reshape(2, 2), stiffness),
        "section_resultants": check(force, b.T @ (area * stresses)),
        "section_compliance": check(u, np.linalg.solve(stiffness, load), atol=1e-12),
        "virtual_work": check(virtual @ force, (b @ virtual) @ (area * stresses)),
        "fiber_permutation": check(observe(fibers[::-1]), base),
        "fiber_subdivision": check(observe(split), base),
    }


def quad_script(material, load, *, axial):
    # One free coordinate. For axial extension the tied edge moves uniformly.
    # For the rebar only node 3 moves, giving u_x(x,y) = x y u_3.
    boundary = "fix 2 0 1\nequalDOF 2 3 1" if axial else "fix 2 1 1"
    mode = "PlaneStrain" if axial else "PlaneStress"
    stage = "updateMaterialStage -material 1 -stage 0" if axial else ""
    response = "[nodeDisp 2 1]" if axial else "[eleForce 1 5]"
    return f"""model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 1 1
node 4 0 1
fix 1 1 1
fix 3 0 1
fix 4 1 1
{boundary}
{material}
element quad 1 1 2 3 4 1 {mode} 1
{stage}
timeSeries Linear 1
pattern Plain 1 1 {{load {2 if axial else 3} {load} 0}}
{_ANALYSIS}puts "ROW [nodeDisp 3 1] [printA -ret] {response}"
"""


def rebar_checks(runner, young, angle):
    material = f"uniaxialMaterial Elastic 2 {young:.17g}\nnDMaterial PlaneStressRebarMaterial 1 2 {angle:.17g}"
    rows = np.array(
        [runner.tcl(quad_script(material, sign, axial=False)) for sign in (-1, 1)]
    )
    u, k, force = rows.T
    if u[0] >= 0 or u[1] <= 0:
        raise ValueError("The two displacement probes must straddle zero")
    c, s = cos(radians(angle)), sin(radians(angle))
    # Integrate E (c² y + cs x)² on the unit square. Use achieved motion
    # because one linear solve with an inconsistent tangent need not balance.
    exact = young * (c**4 / 3 + c**3 * s / 2 + c**2 * s**2 / 3)
    return {
        "stress_projection": check(force, exact * u),
        "projected_tangent": check(k, [exact, exact]),
        "force_derivative": check(k.mean(), (force[1] - force[0]) / (u[1] - u[0])),
    }


def audit(case, runner):
    if case.properties == FIBERS:
        return fiber_checks(runner, **case.parameters)
    if case.properties == REBAR:
        return rebar_checks(runner, **case.parameters)
    bulk, shear = case.parameters["bulk"], case.parameters["shear"]
    material = f"nDMaterial J2CyclicBoundingSurface 1 {shear:.17g} {bulk:.17g} 35 1.8 20000 1 0 0 0.5"
    u, stiffness, tied = runner.tcl(quad_script(material, 1, axial=True))
    constrained = bulk + 4 * shear / 3
    return {
        "constrained_modulus": check(stiffness, constrained),
        "axial_compliance": check([u, tied], [1 / constrained] * 2, atol=1e-12),
    }
