"""Independent plane-stress verification with bilinear quadrilaterals."""

from itertools import product

import numpy as np

from .properties import Experiment, check
from .runner import ProbeError


def _experiment(name, problem, **parameters):
    properties = {
        "patch": (
            "affine_displacement",
            "constant_strain",
            "constant_stress",
            "boundary_reactions",
        ),
        "refinement": ("displacement_convergence", "energy_convergence"),
    }
    return Experiment(
        name, "element", "quad", properties[problem], {"problem": problem, **parameters}
    )


CASES = [
    _experiment(
        "quad-patch",
        "patch",
        young=1800.0,
        poisson=0.26,
        thickness=0.7,
        distortion=0.15,
        gradient=[[0.025, 0.021], [0.0, -0.017]],
    ),
    _experiment(
        "quad-refinement",
        "refinement",
        young=1800.0,
        poisson=0.26,
        thickness=0.7,
        amplitude=[0.17, -0.11],
        divisions=[4, 8, 16],
    ),
]


def generate(rng, index):
    """Alternate distorted patches and manufactured solutions."""
    common = {
        "young": rng.uniform(800.0, 4000.0),
        "poisson": rng.uniform(0.1, 0.38),
        "thickness": rng.uniform(0.5, 1.5),
    }
    name = f"continuum-{index}"
    if index % 2 == 0:
        return _experiment(
            name,
            "patch",
            **common,
            distortion=rng.uniform(0.09, 0.19),
            gradient=[
                [rng.uniform(0.01, 0.04), rng.uniform(0.01, 0.05)],
                [0.0, rng.uniform(-0.03, -0.01)],
            ],
        )
    return _experiment(
        name,
        "refinement",
        **common,
        amplitude=[rng.uniform(0.09, 0.23), rng.uniform(-0.17, -0.05)],
        divisions=[4, 8, 16],
    )


def _mesh(n, distortion=0.0):
    """Unit square with optional offsets of interior nodes in both directions."""
    coordinates = np.array([(i / n, j / n) for j in range(n + 1) for i in range(n + 1)])
    boundary = np.any((coordinates == 0.0) | (coordinates == 1.0), axis=1)
    for i, j in product(range(1, n), repeat=2):
        coordinates[j * (n + 1) + i] += (
            distortion / n * np.array([(-1) ** i, (-1) ** (i + j)])
        )
    bottom_left = np.array([j * (n + 1) + i for j in range(n) for i in range(n)])
    elements = bottom_left[:, None] + np.array([0, 1, n + 2, n + 1])
    return coordinates, elements, boundary


def _material(parameters):
    young, poisson = parameters["young"], parameters["poisson"]
    return (
        young
        / (1 - poisson**2)
        * np.array([[1, poisson, 0], [poisson, 1, 0], [0, 0, (1 - poisson) / 2]])
    )


def _numbers(values):
    return " ".join(format(value, ".17g") for value in values)


def _deck(parameters, coordinates, elements, fixed, loads, *, patch=False):
    lines = [
        "model basic -ndm 2 -ndf 2",
        f"nDMaterial ElasticIsotropic 1 {_numbers([parameters['young'], parameters['poisson']])}",
    ]
    for tag, xy in enumerate(coordinates, 1):
        lines.append(f"node {tag} {_numbers(xy)}")
    for tag, cell in enumerate(elements, 1):
        nodes = " ".join(str(i + 1) for i in cell)
        lines.append(
            f"element quad {tag} {nodes} {parameters['thickness']:.17g} PlaneStress 1"
        )
    support_tags = np.flatnonzero(np.any(fixed, axis=1)) + 1
    for tag in support_tags:
        lines.append(f"fix {tag} {_numbers(fixed[tag - 1].astype(int))}")
    lines.extend(["timeSeries Linear 1", "pattern Plain 1 1 {"])
    for tag, force in enumerate(loads, 1):
        lines.append(f"    load {tag} {_numbers(force)}")
    lines.extend(
        [
            "}",
            "constraints Plain",
            "numberer RCM",
            "system BandGeneral",
            "algorithm Linear",
            "integrator LoadControl 1",
            "analysis Static",
            'if {[analyze 1] != 0} {error "quad solve failed"}',
            "set row {}",
            f"for {{set tag 1}} {{$tag <= {len(coordinates)}}} {{incr tag}} {{",
            "    lappend row [nodeDisp $tag 1] [nodeDisp $tag 2]",
            "}",
        ]
    )
    if patch:
        tags = " ".join(map(str, support_tags))
        lines.extend(
            [
                f"for {{set tag 1}} {{$tag <= {len(elements)}}} {{incr tag}} {{",
                "    foreach value [eleResponse $tag strains] {lappend row $value}",
                "    foreach value [eleResponse $tag stresses] {lappend row $value}",
                "}",
                "reactions",
                f"foreach tag {{{tags}}} {{",
                "    lappend row [nodeReaction $tag 1] [nodeReaction $tag 2]",
                "}",
            ]
        )
    lines.extend(
        [
            "set formatted {}",
            "foreach value $row {lappend formatted [format %.17g $value]}",
            'puts "ROW [join $formatted]"',
        ]
    )
    return "\n".join(lines) + "\n"


def _traction_loads(n, coordinates, stress, thickness):
    """Integrate constant traction against each linear boundary shape function."""
    bottom = list(range(n))
    right = [j * (n + 1) + n for j in range(n)]
    top = [n * (n + 1) + i for i in range(n, 0, -1)]
    left = [j * (n + 1) for j in range(n, 0, -1)]
    loop = bottom + right + top + left
    xx, yy, xy = stress
    tensor = np.array([[xx, xy], [xy, yy]])
    loads = np.zeros_like(coordinates)
    for i, j in zip(loop, loop[1:] + loop[:1]):
        dx, dy = coordinates[j] - coordinates[i]
        # The counterclockwise boundary has outward normal (dy, -dx) / length.
        share = (thickness / 2) * (tensor @ [dy, -dx])
        loads[i] += share
        loads[j] += share
    return loads


def _strain(gradient):
    """Engineering strain from (..., displacement component, coordinate)."""
    return np.stack(
        [
            gradient[..., 0, 0],
            gradient[..., 1, 1],
            gradient[..., 0, 1] + gradient[..., 1, 0],
        ],
        axis=-1,
    )


def _patch(parameters, runner):
    n = 3
    coordinates, elements, boundary = _mesh(n, parameters["distortion"])
    gradient = np.array(parameters["gradient"])
    expected = coordinates @ gradient.T
    strain = _strain(gradient)
    stress = _material(parameters) @ strain
    traction_loads = _traction_loads(n, coordinates, stress, parameters["thickness"])
    # The origin restraints remove translation and the lower-right vertical
    # restraint removes rotation. Reactions supply the omitted traction DOFs.
    fixed = np.zeros_like(coordinates, dtype=bool)
    fixed[0] = True
    fixed[n, 1] = True
    loads = traction_loads.copy()
    loads[fixed] = 0
    row = np.array(
        runner.tcl(_deck(parameters, coordinates, elements, fixed, loads, patch=True))
    )
    displacement_size = 2 * len(coordinates)
    response_size = 24 * len(elements)
    if row.size != displacement_size + response_size + 4:
        raise ProbeError(f"Unexpected quad patch response length {row.size}")
    displacement = row[:displacement_size].reshape(expected.shape)
    response = row[displacement_size : displacement_size + response_size].reshape(
        -1, 2, 4, 3
    )
    reaction = row[displacement_size + response_size :].reshape(-1, 2)
    return {
        "affine_displacement": check(displacement[~boundary], expected[~boundary]),
        "constant_strain": check(
            response[:, 0], np.broadcast_to(strain, response[:, 0].shape)
        ),
        "constant_stress": check(
            response[:, 1], np.broadcast_to(stress, response[:, 1].shape)
        ),
        "boundary_reactions": check(
            reaction, np.where(fixed, traction_loads, 0)[np.any(fixed, axis=1)]
        ),
    }


def _manufactured(points, amplitude, material):
    """u=(a,b) x(1-x)y(1-y), with engineering shear and b=-div(sigma)."""
    x, y = np.moveaxis(points, -1, 0)
    px, py = x * (1 - x), y * (1 - y)
    dpx, dpy = 1 - 2 * x, 1 - 2 * y
    displacement = (px * py)[..., None] * amplitude
    slope = np.stack([dpx * py, px * dpy], axis=-1)
    strain = _strain(amplitude[:, None] * slope[..., None, :])
    xx, yy, xy = -2 * py, -2 * px, dpx * dpy
    a, b = amplitude
    normal, coupling, shear = material[0, 0], material[0, 1], material[2, 2]
    mixed = coupling + shear
    force = -np.stack(
        [
            a * (normal * xx + shear * yy) + b * mixed * xy,
            b * (shear * xx + normal * yy) + a * mixed * xy,
        ],
        axis=-1,
    )
    return displacement, strain, force


def _refinement_level(parameters, n, runner):
    coordinates, elements, boundary = _mesh(n)
    material = _material(parameters)
    amplitude = np.array(parameters["amplitude"])
    thickness = parameters["thickness"]
    # Tensor-product quadrature on [0,1]^2 exactly integrates this polynomial
    # body load and the squared field errors on the uniform square cells.
    points, weights = np.polynomial.legendre.leggauss(3)
    h = 1 / n
    loads = np.zeros_like(coordinates)
    quadrature = []
    for (p, wp), (q, wq) in product(zip(points, weights), repeat=2):
        r, s = (1 + p) / 2, (1 + q) / 2
        shape = np.array([(1 - r) * (1 - s), r * (1 - s), r * s, (1 - r) * s])
        gradient = (
            np.array([[-(1 - s), -(1 - r)], [1 - s, -r], [s, r], [-s, 1 - r]]) / h
        )
        xy = coordinates[elements[:, 0]] + h * np.array([r, s])
        exact_u, exact_strain, force = _manufactured(xy, amplitude, material)
        weight = thickness * h**2 * wp * wq / 4
        np.add.at(loads, elements, weight * shape[None, :, None] * force[:, None, :])
        quadrature.append((weight, shape, gradient, exact_u, exact_strain))

    row = np.array(
        runner.tcl(
            _deck(
                parameters,
                coordinates,
                elements,
                np.repeat(boundary[:, None], 2, axis=1),
                loads,
            )
        )
    )
    if row.size != coordinates.size:
        raise ProbeError(f"Unexpected quad refinement response length {row.size}")
    nodal = row.reshape(coordinates.shape)[elements]
    displacement_error = energy_error = displacement_norm = energy_norm = 0.0
    for weight, shape, gradient, exact_u, exact_strain in quadrature:
        error_u = shape @ nodal - exact_u
        error_strain = _strain(nodal.transpose(0, 2, 1) @ gradient) - exact_strain
        displacement_error += weight * np.sum(error_u**2)
        energy_error += weight * np.sum((error_strain @ material) * error_strain)
        displacement_norm += weight * np.sum(exact_u**2)
        energy_norm += weight * np.sum((exact_strain @ material) * exact_strain)
    return [
        np.sqrt(displacement_error / displacement_norm),
        np.sqrt(energy_error / energy_norm),
    ]


def _convergence(divisions, errors, order, limit):
    """Compare all successive slopes and retain relative norms at each level."""
    if min(errors) <= 0:
        return {
            "verdict": "inconclusive",
            "reason": "Zero relative error leaves the logarithmic slope undefined",
            "divisions": list(divisions),
            "relative_errors": list(errors),
        }
    slopes = np.log(errors[:-1] / errors[1:]) / np.log(divisions[1:] / divisions[:-1])
    verdict = check(slopes, np.full(slopes.shape, order), atol=0.2, rtol=0.0)
    if errors[-1] > limit:
        verdict["verdict"] = "contradicted"
    return {
        **verdict,
        "divisions": divisions.tolist(),
        "relative_errors": errors.tolist(),
        "observed_orders": slopes.tolist(),
        "maximum_finest_relative_error": limit,
    }


def audit(case, runner):
    parameters = case.parameters
    if parameters["problem"] == "patch":
        return _patch(parameters, runner)
    divisions = np.array(parameters["divisions"])
    errors = np.array([_refinement_level(parameters, n, runner) for n in divisions])
    return {
        "displacement_convergence": _convergence(divisions, errors[:, 0], 2.0, 0.02),
        "energy_convergence": _convergence(divisions, errors[:, 1], 1.0, 0.13),
    }
