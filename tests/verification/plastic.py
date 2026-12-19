"""Three-dimensional perfect J2 plasticity and isochoric flow."""

import numpy as np

from .properties import Experiment, check
from .runner import ProbeError


def _case(name, **parameters):
    return Experiment(
        name,
        "nDMaterial",
        "J2Plasticity",
        (
            "imposed_strain_history",
            "plastic_incompressibility",
            "pressure_independence",
            "j2_radial_return",
        ),
        parameters,
    )


CASES = [
    _case(
        "j2-isochoric-flow",
        bulk=28000.0,
        shear=10000.0,
        yield_stress=42.0,
        pressure_strain=0.0025,
        direction=[0.83, -0.44, -0.39, 0.7, -0.32, 0.17],
    )
]


def generate(rng, index):
    xx, yy = rng.uniform(0.5, 1.0), rng.uniform(-0.6, -0.3)
    return _case(
        f"plastic-{index}",
        bulk=rng.uniform(20000.0, 40000.0),
        shear=rng.uniform(7500.0, 15000.0),
        yield_stress=rng.uniform(30.0, 60.0),
        pressure_strain=rng.uniform(0.0015, 0.003),
        direction=[
            xx,
            yy,
            -xx - yy,
            rng.uniform(0.2, 0.9),
            rng.uniform(-0.7, -0.2),
            0.2,
        ],
    )


def _deviatoric(values):
    result = values.copy()
    result[..., :3] -= result[..., :3].mean(axis=-1, keepdims=True)
    return result


def _tensor_norm(values):
    """Physical-component Voigt norm with two copies of each off-diagonal."""
    return np.sqrt(np.sum(values**2 * [1, 1, 1, 2, 2, 2], axis=-1))


_CORNERS = np.array(
    [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
)
_FACTORS = np.array([0.1, 1.0, 0.85, -1.0])


def _history(parameters, hydrostatic):
    direction = np.array(parameters["direction"])
    strain_tensor = direction / [1, 1, 1, 2, 2, 2]
    radius = np.sqrt(2 / 3) * parameters["yield_stress"]
    excursion = direction * (
        2.5 * radius / (2 * parameters["shear"] * _tensor_norm(strain_tensor))
    )
    if hydrostatic:
        excursion[:3] += parameters["pressure_strain"]
    return _FACTORS[:, None] * excursion


def _oracle(parameters, history):
    """Perfect plastic backward Euler is a projection to a deviatoric sphere."""
    bulk, shear, yield_stress = (
        parameters[key] for key in ("bulk", "shear", "yield_stress")
    )
    radius = np.sqrt(2 / 3) * yield_stress
    plastic = np.zeros(6)
    stresses = []
    for engineering in history:
        strain = engineering / [1, 1, 1, 2, 2, 2]
        dev_strain = _deviatoric(strain)
        trial = 2 * shear * (dev_strain - plastic)
        stress = trial * (radius / max(radius, _tensor_norm(trial)))
        plastic = dev_strain - stress / (2 * shear)
        stress[:3] += bulk * np.sum(strain[:3])
        stresses.append(stress)
    return np.array(stresses)


def _strain_tensor(engineering):
    xx, yy, zz, xy, yz, zx = np.moveaxis(engineering, -1, 0)
    return np.moveaxis(
        np.array([[xx, xy / 2, zx / 2], [xy / 2, yy, yz / 2], [zx / 2, yz / 2, zz]]),
        (0, 1),
        (-2, -1),
    )


def _deck(parameters, history):
    bulk, shear, yield_stress = (
        parameters[key] for key in ("bulk", "shear", "yield_stress")
    )
    lines = [
        "model basic -ndm 3 -ndf 3",
        f"nDMaterial J2Plasticity 1 {bulk:.17g} {shear:.17g} {yield_stress:.17g} {yield_stress:.17g} 0 0",
    ]
    for tag, point in enumerate(_CORNERS, 1):
        lines.append(f"node {tag} {' '.join(map(str, point))}")
    lines.append("element stdBrick 1 1 2 3 4 5 6 7 8 1")
    motion = _CORNERS @ _strain_tensor(history[1])
    path = " ".join(format(value, ".17g") for value in _FACTORS)
    lines.extend(
        [f"timeSeries Path 1 -dt 1 -values {{0 {path} 0}}", "pattern Plain 1 1 {"]
    )
    for node, displacement in enumerate(motion, 1):
        for axis, value in enumerate(displacement, 1):
            lines.append(f"    sp {node} {axis} {value:.17g}")
    lines.append("}")
    lines.extend(
        [
            "constraints Lagrange 1 1",
            "numberer Plain",
            "system FullGeneral",
            "test NormDispIncr 1e-12 20",
            "algorithm Newton",
            "integrator LoadControl 1",
            "analysis Static",
            "set row {}",
            f"for {{set step 0}} {{$step < {len(history)}}} {{incr step}} {{",
            '    if {[analyze 1] != 0} {error "J2 solve failed"}',
            "    foreach value [eleForce 1] {lappend row [format %.17g $value]}",
            "    foreach tag {1 2 3 4 5 6 7 8} {foreach value [nodeDisp $tag] {lappend row [format %.17g $value]}}",
            "}",
            'puts "ROW [join $row]"',
        ]
    )
    return "\n".join(lines) + "\n"


def _observe(parameters, history, runner):
    values = np.array(runner.tcl(_deck(parameters, history)))
    if values.size != len(history) * 48:
        raise ProbeError(f"Unexpected J2 history response length {values.size}")
    forces, displacement = values.reshape(-1, 2, 8, 3).transpose(1, 0, 2, 3)
    # For the unit cube, homogeneous stress is the first moment of internal
    # nodal forces. Displacements use the affine coefficients at the origin.
    tensor = forces.transpose(0, 2, 1) @ _CORNERS
    gradient = (displacement[:, [1, 3, 4]] - displacement[:, :1]).transpose(0, 2, 1)
    measured_strain = _voigt(gradient + gradient.transpose(0, 2, 1)) / [
        2,
        2,
        2,
        1,
        1,
        1,
    ]
    return _voigt(tensor), measured_strain, displacement


def _voigt(tensor):
    return tensor[..., [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]


def audit(case, runner):
    parameters = case.parameters
    history = _history(parameters, hydrostatic=True)
    stress, observed, motion = _observe(parameters, history, runner)
    other_history = _history(parameters, hydrostatic=False)
    other_stress, _, other_motion = _observe(parameters, other_history, runner)
    mean_stress = stress[:, :3].mean(axis=1)
    strain = observed / [1, 1, 1, 2, 2, 2]
    bulk = parameters["bulk"]
    elastic = _deviatoric(stress) / (2 * parameters["shear"])
    elastic[:, :3] += mean_stress[:, None] / (3 * bulk)
    plastic = strain - elastic
    plastic_norm = _tensor_norm(plastic)
    trace_claim = check(
        np.sum(plastic[:, :3], axis=1), np.zeros(len(plastic)), atol=1e-10
    )
    # Exclude a model that satisfies the trace identity by staying elastic.
    minimum_plastic_norm = parameters["yield_stress"] / (4 * parameters["shear"])
    if plastic_norm[1] < minimum_plastic_norm:
        trace_claim["verdict"] = "contradicted"
    tolerance = 1e-7 * parameters["yield_stress"]
    expected_pressure_shift = np.zeros_like(stress)
    expected_pressure_shift[:, :3] = (
        3 * bulk * parameters["pressure_strain"] * _FACTORS
    )[:, None]
    return {
        "imposed_strain_history": check(
            [motion, other_motion],
            [
                _CORNERS @ _strain_tensor(history),
                _CORNERS @ _strain_tensor(other_history),
            ],
        ),
        "plastic_incompressibility": {
            **trace_claim,
            "plastic_tensor_norm": plastic_norm.tolist(),
            "minimum_loaded_plastic_norm": minimum_plastic_norm,
        },
        "pressure_independence": check(
            stress - other_stress, expected_pressure_shift, atol=tolerance
        ),
        "j2_radial_return": check(
            [stress, other_stress],
            [_oracle(parameters, history), _oracle(parameters, other_history)],
            atol=tolerance,
        ),
    }
