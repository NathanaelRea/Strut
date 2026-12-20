"""One-variable controls. All material pairs share geometry, motion and loads."""

from itertools import product

from gen_synthetic_case import _rc_materials

from .domains import generate

PAIRS = tuple(
    product(
        ("Concrete01", "Concrete02", "Concrete04"),
        ("Steel01", "Steel02"),
        ("force", "disp"),
    )
)
ELEMENTS = ("steel-frame", "braced-frame", "hinges", "elastic-frame", "shell")
CONTROLS = tuple("-".join(pair) for pair in PAIRS) + ELEMENTS


def model(control, seed, size, steps):
    if control in ELEMENTS:
        return generate(control, seed, size, steps)
    concrete, steel, form = control.split("-")
    case = generate("rc-frame", seed, size, steps)
    materials = _rc_materials()
    for m in materials:
        p = m["params"]
        if m["type"] == "Concrete02":
            m["type"] = concrete
            if concrete == "Concrete01":
                m["params"] = {k: p[k] for k in ("fpc", "epsc0", "fpcu", "epscu")}
            elif concrete == "Concrete04":
                m["params"] = {k: p[k] for k in ("fpc", "epsc0", "epscu")}
                m["params"]["Ec"] = 2 * p["fpc"] / p["epsc0"]
        elif steel == "Steel01":
            m.update(type=steel, params={k: p[k] for k in ("Fy", "E0", "b")})
    case["materials"] = materials
    for element in case["elements"]:
        element.update(type=form + "BeamColumn2d", integration="Lobatto")
    return case
