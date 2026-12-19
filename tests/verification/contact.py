"""Penalty contact and Coulomb friction against a closed-form spring balance."""

from textwrap import dedent

import numpy as np

from .properties import Experiment, check
from .runner import ProbeError


def _case(name, **parameters):
    return Experiment(
        name,
        "element",
        "zeroLengthContact2D",
        (
            "normal_complementarity",
            "stick_slip_equilibrium",
            "friction_force_readback",
            "contact_action_reaction",
        ),
        parameters,
    )


CASES = [
    _case(
        "contact-penalty-friction",
        normal_stiffness=10000.0,
        tangential_stiffness=4000.0,
        support_stiffness=180.0,
        friction=0.35,
        compression=24.0,
    )
]


def generate(rng, index):
    return _case(
        f"contact-{index}",
        normal_stiffness=rng.uniform(6000.0, 12000.0),
        tangential_stiffness=rng.uniform(2000.0, 5000.0),
        support_stiffness=rng.uniform(100.0, 250.0),
        friction=rng.uniform(0.2, 0.5),
        compression=rng.uniform(15.0, 35.0),
    )


def _deck(parameters, fx, fy):
    return dedent(
        f"""\
        model basic -ndm 2 -ndf 2
        node 1 0 0
        node 2 0 0
        fix 1 1 1
        uniaxialMaterial Elastic 10 {parameters["support_stiffness"]:.17g}
        element zeroLength 10 1 2 -mat 10 10 -dir 1 2
        element zeroLengthContact2D 1 2 1 {parameters["normal_stiffness"]:.17g} {parameters["tangential_stiffness"]:.17g} {parameters["friction"]:.17g} -normal 0 1
        timeSeries Linear 1
        pattern Plain 1 1 {{load 2 {fx:.17g} {fy:.17g}}}
        constraints Plain
        numberer Plain
        system BandGeneral
        test NormDispIncr 1e-12 30
        algorithm Newton
        integrator LoadControl 1
        analysis Static
        if {{[analyze 1] != 0}} {{error "contact solve failed"}}
        set row [list [nodeDisp 2 1] [nodeDisp 2 2]]
        foreach query {{force pressure gap}} {{
            foreach value [eleResponse 1 $query] {{lappend row $value}}
        }}
        set formatted {{}}
        foreach value $row {{lappend formatted [format %.17g $value]}}
        puts "ROW [join $formatted]"
        """
    )


def _predict(parameters, fx, fy):
    kn, kt = parameters["normal_stiffness"], parameters["tangential_stiffness"]
    support, mu = parameters["support_stiffness"], parameters["friction"]
    uy = fy / (support + kn if fy < 0 else support)
    pressure = kn * max(-uy, 0.0)
    stick_shear = kt * fx / (kt + support)
    shear = np.clip(stick_shear, -mu * pressure, mu * pressure)
    ux = (fx - shear) / support
    return [ux, uy, shear, pressure]


def audit(case, runner):
    parameters = case.parameters
    compression = parameters["compression"]
    support, kn, kt = (
        parameters[name]
        for name in ("support_stiffness", "normal_stiffness", "tangential_stiffness")
    )
    _, _, _, pressure = _predict(parameters, 0, -compression)
    slip_load = parameters["friction"] * pressure * (1 + support / kt)
    loads = [
        (slip_load / 2, compression / 3),
        (slip_load / 2, -compression),
        (2 * slip_load, -compression),
        (-2 * slip_load, -compression),
    ]
    names = ["open", "stick", "slide_positive", "slide_negative"]
    rows = [runner.tcl(_deck(parameters, fx, fy)) for fx, fy in loads]
    if any(len(row) != 8 for row in rows):
        raise ProbeError("Expected displacement, four contact forces, pressure and gap")
    ux, uy, fx_secondary, fy_secondary, fx_primary, fy_primary, p, penetration = (
        np.array(rows).T
    )
    exact_ux, exact_uy, exact_shear, exact_p = np.array(
        [_predict(parameters, fx, fy) for fx, fy in loads]
    ).T

    # The sign convention is positive penetration. The corrected aperture
    # removes elastic penetration and is complementary to the pressure.
    aperture = -penetration + p / kn
    complementarity = p * aperture
    normal = np.column_stack(
        [uy, penetration, p, -fy_secondary, aperture, complementarity]
    )
    exact_normal = np.column_stack(
        [
            exact_uy,
            -exact_uy,
            exact_p,
            exact_p,
            np.maximum(exact_uy, 0),
            np.zeros_like(p),
        ]
    )
    return {
        "normal_complementarity": {
            **check(normal, exact_normal),
            "states": names,
            "components": [
                "uy",
                "penetration",
                "pressure",
                "normal_force",
                "corrected_aperture",
                "complementarity_product",
            ],
        },
        "stick_slip_equilibrium": {
            **check(
                np.column_stack([ux, np.array(loads)[:, 0] - support * ux]),
                np.column_stack([exact_ux, exact_shear]),
            ),
            "states": names,
            "components": ["ux", "tangential_force_from_equilibrium"],
        },
        "friction_force_readback": {
            **check(
                np.column_stack([fx_secondary, fx_primary]),
                np.column_stack([exact_shear, -exact_shear]),
            ),
            "states": names,
            "components": ["secondary_tangential_force", "primary_tangential_force"],
        },
        "contact_action_reaction": {
            **check(
                np.column_stack([fx_secondary + fx_primary, fy_secondary + fy_primary]),
                np.zeros((len(names), 2)),
            ),
            "states": names,
            "components": ["summed_contact_force_x", "summed_contact_force_y"],
        },
    }
