"""Seeded earthquake cases on slices of the reconstructed MegaTall Model1."""

from copy import deepcopy
from functools import cache
from random import Random

import ci_benchmark
from megatall_slice import _material_closure, _section_materials, build_slice

from .excitation import motion
from .seed import stream

_HEIGHTS = {"small": 6.0, "medium": 12.0, "large": 30.0}
_DT = 0.01


@cache
def _source() -> dict:
    return ci_benchmark._megatall_source()


def _vary_frame_materials(case: dict, rng: Random) -> None:
    frame_materials = set()
    preserved_materials = {
        int(element["material"])
        for element in case["elements"]
        if "material" in element
    }
    for section in case["sections"]:
        materials = _section_materials(section)
        if section["type"] == "FiberSection3d":
            frame_materials.update(materials)
        else:
            preserved_materials.update(materials)

    by_id = {int(material["id"]): material for material in case["materials"]}
    preserved_materials = _material_closure(by_id, preserved_materials)
    concrete02 = bool(rng.randrange(2))
    steel02 = bool(rng.randrange(2))
    for material_id in sorted(frame_materials - preserved_materials):
        material = by_id[material_id]
        params = material["params"]
        if material["type"] in ("Concrete01", "Concrete02"):
            strength = rng.uniform(0.96, 1.04)
            envelope = {
                "fpc": params["fpc"] * strength,
                "epsc0": params["epsc0"],
                "fpcu": params["fpcu"] * strength,
                "epscu": params["epscu"],
            }
            if concrete02:
                # Use the compressive envelope with modest tensile resistance.
                envelope.update(
                    rat=0.1,
                    ft=0.04 * abs(envelope["fpc"]),
                    Ets=0.1 * abs(envelope["fpc"] / envelope["epsc0"]),
                )
            material.update(
                type="Concrete02" if concrete02 else "Concrete01", params=envelope
            )
        elif material["type"] in ("Steel01", "Steel02"):
            steel = {
                "Fy": params["Fy"] * rng.uniform(0.96, 1.04),
                "E0": params["E0"],
                "b": params["b"],
            }
            if steel02:
                steel.update(R0=18.5, cR1=0.925, cR2=0.15)
            material.update(type="Steel02" if steel02 else "Steel01", params=steel)


def generate(seed: int, size: str, steps: int) -> dict:
    """Build a staged gravity and fixed-step Newmark case in SI units."""
    if size not in _HEIGHTS:
        raise ValueError(f"unknown simulation size {size!r}")
    if steps < 1:
        raise ValueError("simulation steps must be positive")
    acceleration = motion(seed, steps)
    case = deepcopy(
        build_slice(
            _source(),
            0.0,
            _HEIGHTS[size],
            types=None,
            keep_diaphragms=True,
            lateral=0.05,
            load_scale=1.0,
            steps=4,
            name=f"simulation_megatall_{size}_{seed}",
            record_every=50,
            # Initialize the transient stage and extract participating masses.
            # The slice's own ground motion is replaced below.
            transient_steps=1,
        )
    )
    _vary_frame_materials(case, stream(seed, "materials"))

    quake = case["analysis"]["stages"][-1]
    quake["analysis"].update(dt=_DT, steps=steps)
    path = next(series for series in case["time_series"] if series["type"] == "Path")
    path.update(dt=_DT, factor=1.0, values=acceleration)
    case["recorders"] = [
        recorder
        for recorder in case["recorders"]
        if recorder["type"] == "node_displacement"
    ]
    for recorder in case["recorders"]:
        recorder["precision"] = 16
    case["benchmark_size"] = size
    case["metadata"].update(
        units="SI", simulation_domain="megatall", simulation_seed=seed
    )
    return case
