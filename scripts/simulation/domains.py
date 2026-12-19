"""Generate structural models for seeded earthquake simulations."""

from argparse import Namespace
from random import Random

from gen_synthetic_case import (
    _staged_gravity_then_quake,
    build_elastic_frame2d,
    build_rc_frame2d,
    build_rc_frame3d,
    build_shell_wall,
)

from .excitation import motion
from .seed import stream

DOMAINS = (
    "rc-frame",
    "steel-frame",
    "mixed",
    "elastic-frame",
    "braced-frame",
    "hinges",
    "shell",
    "tower",
)
SIZES = ("small", "medium", "large")
DT = 0.01
INCHES_PER_METRE = 1.0 / 0.0254


def _steel(case: dict, rng: Random, fiber_target: int | None) -> tuple[int, int]:
    material = len(case["materials"]) + 1
    fy = rng.uniform(46.0, 65.0)
    modulus = rng.uniform(28000.0, 30000.0)
    params = {"Fy": fy, "E0": modulus, "b": rng.uniform(0.008, 0.025)}
    model = rng.choice(("Steel01", "Steel02"))
    if model == "Steel02":
        params.update(R0=18.0, cR1=0.925, cR2=0.15)
    case["materials"].append({"id": material, "type": model, "params": params})

    section = len(case["sections"]) + 1
    depth = rng.uniform(14.0, 21.0)
    flange = rng.uniform(6.0, 10.0)
    tf = rng.uniform(0.6, 1.0)
    tw = rng.uniform(0.35, 0.55)
    h = depth / 2.0
    steel_patches = [
        (-h, -h + tf, flange, 2),
        (-h + tf, h - tf, tw, 6),
        (h - tf, h, flange, 2),
    ]
    if fiber_target is not None:
        steel_patches[1] = (-h + tf, h - tf, tw, fiber_target - 4)
    case["sections"].append(
        {
            "id": section,
            "type": "FiberSection2d",
            "params": {
                "patches": [
                    {
                        "type": "rect",
                        "material": material,
                        "num_subdiv_y": divisions,
                        "num_subdiv_z": 1 if fiber_target is not None else 2,
                        "y_i": bottom,
                        "y_j": top,
                        "z_i": -width / 2.0,
                        "z_j": width / 2.0,
                    }
                    for bottom, top, width, divisions in steel_patches
                ],
                "layers": [],
            },
        }
    )
    return material, section


def _base_hinges(case: dict, rng: Random) -> None:
    bases = [node for node in case["nodes"] if node.get("constraints")]
    for node in bases:
        support = {**node, "id": len(case["nodes"]) + 1}
        case["nodes"].append(support)
        node["constraints"] = [1, 2]
        material = len(case["materials"]) + 1
        case["materials"].append(
            {
                "id": material,
                "type": "Steel01",
                "params": {
                    "Fy": rng.uniform(110.0, 290.0),
                    "E0": rng.uniform(600000.0, 1200000.0),
                    "b": rng.uniform(0.04, 0.10),
                },
            }
        )
        case["elements"].append(
            {
                "id": len(case["elements"]) + 1,
                "type": "zeroLength",
                "nodes": [support["id"], node["id"]],
                "materials": [material],
                "dirs": [6],
            }
        )


def _frame_variant(
    case: dict, domain: str, layout: Random, material_rng: Random, args: Namespace
):
    if domain == "elastic-frame":
        return

    # RC and mixed models already have gravity and a nonlinear transient stage.
    if domain != "mixed":
        gravity = [
            {"node": mass["node"], "dof": 2, "value": -386.4 * mass["value"]}
            for mass in case["masses"]
            if mass["dof"] == 2
        ]
        case["analysis"] = _staged_gravity_then_quake(
            [],
            gravity,
            args.steps,
            DT,
            args.system,
            "Newton",
            "Plain",
            case.pop("rayleigh"),
            1,
        )
        case["time_series"].insert(0, {"tag": 101, "type": "Linear", "factor": 1.0})
        case["pattern"] = {"type": "Plain", "tag": 101, "time_series": 101}

    if domain == "hinges":
        _base_hinges(case, material_rng)
        return

    material, section = _steel(
        case, material_rng, args.fiber_target if domain == "steel-frame" else None
    )
    first_beam = (args.bays + 1) * args.stories + 1
    if domain == "braced-frame":
        # Trace one braced bay per story, alternating diagonal orientation.
        brace_area = material_rng.uniform(3.0, 10.0)
        stride = args.bays + 1
        phase = layout.randrange(2)
        for story in range(args.stories):
            bay = layout.randrange(args.bays)
            bottom = story * stride + bay + 1
            offset = (story + phase) % 2
            case["elements"].append(
                {
                    "id": len(case["elements"]) + 1,
                    "type": "truss",
                    "nodes": [bottom + offset, bottom + stride + 1 - offset],
                    "area": brace_area,
                    "material": material,
                }
            )
        case["sections"].pop()  # Braces use the uniaxial material directly.
        return

    mixed_steel_id = layout.randrange(first_beam, len(case["elements"]) + 1)
    for element in case["elements"]:
        if domain == "mixed" and args.boundary and element["id"] != mixed_steel_id:
            continue
        beam = element["id"] >= first_beam
        if domain == "mixed" and not beam:
            continue
        element.update(
            type="forceBeamColumn2d",
            section=section,
            integration="Lobatto",
            num_int_pts=args.int_pts,
        )


def _tower(case: dict, args: Namespace, rng: Random) -> None:
    # Share the frame joints at the two returns of an L-shaped shell core.
    case["metadata"]["prototype"] = "frame and shell core tower"
    case["materials"] = []
    for section in case["sections"]:
        area, inertia = (856.0, 62000.0) if section["id"] == 1 else (570.0, 30000.0)
        section["type"] = "ElasticSection3d"
        section["params"] = {
            "E": rng.uniform(3200.0, 4300.0),
            "G": 1500.0,
            "A": area,
            "Iy": inertia,
            "Iz": inertia,
            "J": inertia,
        }
    for element in case["elements"]:
        element["type"] = "elasticBeamColumn3d"
        element["geomTransf"] = "Linear"
        del element["integration"], element["num_int_pts"]
    case["sections"].append(
        {
            "id": 3,
            "type": "ElasticMembranePlateSection",
            "params": {
                "E": rng.uniform(3400.0, 4600.0),
                "nu": 0.21,
                "h": rng.uniform(8, 14),
                "rho": 0.0,
            },
        }
    )
    stride = 2 * (args.bays + 1)
    for story in range(args.stories):
        corner = story * stride + 1
        for across in (1, args.bays + 1):
            case["elements"].append(
                {
                    "id": len(case["elements"]) + 1,
                    "type": "shell",
                    "nodes": [
                        corner,
                        corner + across,
                        corner + across + stride,
                        corner + stride,
                    ],
                    "section": 3,
                }
            )


def _vary_rc_materials(case: dict, rng: Random, boundary: bool) -> None:
    concrete01 = not boundary and rng.choice((False, True))
    steel01 = not boundary and rng.choice((False, True))
    for material in case["materials"][:3]:
        params = material["params"]
        if material["type"] == "Concrete02":
            factor = rng.uniform(0.9, 1.12)
            for key in ("fpc", "fpcu", "ft", "Ets"):
                params[key] *= factor
            if concrete01:
                material["type"] = "Concrete01"
                material["params"] = {
                    key: params[key] for key in ("fpc", "epsc0", "fpcu", "epscu")
                }
        else:
            params["Fy"] *= rng.uniform(0.9, 1.14)
            if steel01:
                material["type"] = "Steel01"
                material["params"] = {key: params[key] for key in ("Fy", "E0", "b")}


def _vary_model(
    case: dict, layout: Random, material_rng: Random, mass_rng: Random
) -> None:
    # Diaphragm offsets are computed by the original builder.
    if not case.get("mp_constraints"):
        axes = ("x", "y", "z") if case["model"]["ndm"] == 3 else ("x", "y")
        for axis in axes:
            coordinates = {}
            scaled = previous = 0.0
            for value in sorted({node[axis] for node in case["nodes"]}):
                scaled += (value - previous) * layout.uniform(0.88, 1.12)
                coordinates[value] = scaled
                previous = value
            for node in case["nodes"]:
                node[axis] = coordinates[node[axis]]

    for section in case["sections"]:
        if section["type"] == "ElasticSection2d":
            section["params"]["A"] *= material_rng.uniform(0.85, 1.2)
            section["params"]["I"] *= material_rng.uniform(0.8, 1.3)
        elif section["type"] == "ElasticMembranePlateSection":
            section["params"]["h"] *= material_rng.uniform(0.8, 1.2)

    node_scale = {}
    for mass in case["masses"]:
        if mass["node"] not in node_scale:
            node_scale[mass["node"]] = mass_rng.uniform(0.85, 1.15)
        mass["value"] *= node_scale[mass["node"]]

    if case["model"]["ndm"] == 2 and case["analysis"]["type"] == "staged":
        for load in case["analysis"]["stages"][0]["loads"]:
            load["value"] *= node_scale[load["node"]]


def generate(
    domain: str, seed: int, size: str, steps: int, *, boundary: bool = False
) -> dict:
    """Build a reproducible Strut case with a Newmark earthquake stage."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown simulation domain {domain!r}")
    if size not in SIZES:
        raise ValueError(f"unknown simulation size {size!r}")
    if steps < 1:
        raise ValueError("simulation steps must be positive")

    layout = stream(seed, "layout")
    material_rng = stream(seed, "materials")
    scale = SIZES.index(size)
    bays, stories = ((1, 1), (5, 8), (9, 14))[scale]
    if domain == "elastic-frame":
        bays, stories = ((1, 1), (10, 10), (15, 20))[scale]
    elif domain == "shell":
        bays, stories = ((1, 2), (10, 20), (15, 30))[scale]
    elif domain == "tower":
        bays, stories = ((1, 5), (2, 12), (3, 24))[scale]
    if boundary and domain == "elastic-frame":
        stories += seed % 3 - 1 if scale else seed % 2
    else:
        bays += layout.randrange(2)
        stories += layout.randrange(2)

    args = Namespace(
        bays=bays,
        bays_z=1,
        stories=stories,
        steps=steps,
        dt=DT,
        peak_accel=0.0,
        name=f"simulation_{domain}_{size}_{seed}",
        element="forceBeamColumn3d" if domain == "tower" else "forceBeamColumn2d",
        fiber_subdiv=3 if boundary else layout.choice((2, 3, 4)),
        boundary=boundary,
        fiber_target=31 + seed % 3 if boundary else None,
        int_pts=layout.choice((3, 4, 5)),
        geom_transf=layout.choice(("Linear", "PDelta")),
        gravity="nodal",
        rigid_diaphragm=domain == "tower"
        or (domain == "rc-frame" and bool(layout.randrange(2))),
        system="SparseSYM" if scale else "BandGeneral",
        algorithm="Newton",
        nonlinear_driver=False,
    )
    # OpenSees SparseSYM fails gravity on transformed diaphragm systems.
    if args.rigid_diaphragm and scale:
        args.system = "UmfPack"
    if domain in ("rc-frame", "mixed"):
        case = build_rc_frame2d(args)
        _vary_rc_materials(case, material_rng, boundary)
        if domain == "mixed" and stream(seed, "concrete-formulation").random() >= 0.75:
            # Keep the standard core and rebar, and exercise generic fibers in the cover.
            cover = case["materials"][1]
            params = cover["params"]
            cover.update(
                type="Concrete04",
                params={
                    "fpc": params["fpc"],
                    "epsc0": params["epsc0"],
                    "epscu": -0.02,
                    "Ec": 2.0 * params["fpc"] / params["epsc0"],
                },
            )
        if domain == "rc-frame" and not boundary:
            integration = stream(seed, "rc-integration")
            if integration.random() < 0.15:
                rule = integration.choice(("Legendre", "Lobatto"))
                for element in case["elements"]:
                    element.update(type="dispBeamColumn2d", integration=rule)
        if boundary and domain == "rc-frame":
            for section, target in zip(case["sections"], (63, 47), strict=True):
                params = section["params"]
                count = sum(
                    patch["num_subdiv_y"] * patch["num_subdiv_z"]
                    for patch in params["patches"]
                ) + sum(layer["num_bars"] for layer in params["layers"])
                params["layers"][-1]["num_bars"] += target + seed % 3 - count
    elif domain == "shell":
        case = build_shell_wall(args)
        case["pattern"]["direction"] = layout.choice((1, 3))
    elif domain == "tower":
        case = build_rc_frame3d(args)
        _tower(case, args, material_rng)
        case["analysis"]["stages"][-1]["pattern"]["direction"] = layout.choice((1, 3))
    else:
        case = build_elastic_frame2d(args)
    if domain in ("steel-frame", "mixed", "elastic-frame", "braced-frame", "hinges"):
        _frame_variant(case, domain, layout, material_rng, args)

    _vary_model(case, layout, material_rng, stream(seed, "masses"))
    for stage in case["analysis"].get("stages", []):
        stage["analysis"].update(test_type="NormDispIncr", tol=1.0e-10, max_iters=30)
    path = next(series for series in case["time_series"] if series["type"] == "Path")
    path["values"] = [value * INCHES_PER_METRE for value in motion(seed, steps)]
    for recorder in case["recorders"]:
        recorder["precision"] = 16
    case["benchmark_size"] = size
    case["metadata"].update(
        simulation_domain=domain, simulation_seed=seed, simulation_boundary=boundary
    )
    return case
