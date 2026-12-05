import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


STEEL_PARAMS = {
    "SteelMPF": {
        "fyp": 66.8,
        "fyn": 68.0,
        "E0": 29000.0,
        "bp": 0.01,
        "bn": 0.012,
        "R0": 18.0,
        "cR1": 0.925,
        "cR2": 0.15,
    },
    "Hysteretic": {
        "values": [
            66.8,
            0.0023,
            80.0,
            0.05,
            -66.8,
            -0.0023,
            -80.0,
            -0.05,
            0.35,
            0.6,
            0.02,
            0.01,
            0.25,
        ],
    },
    "Steel4": {
        "values": [
            66.8,
            29000.0,
            0.01,
            18.0,
            0.925,
            0.15,
            0.012,
            17.0,
            0.91,
            0.2,
            0.02,
            1.0,
            0.003,
            4.0,
            0.5,
            0.018,
            1.05,
            0.004,
            4.5,
            95.0,
            7.0,
            90.0,
            8.0,
            1.0,
            2.0,
        ],
    },
}


@pytest.mark.parametrize(
    "threads,concrete,thermal,dimension,steel",
    [
        ("1", "Concrete02", False, 3, "Steel02"),
        ("8", "Concrete02", False, 3, "Steel02"),
        ("1", "Concrete01", False, 3, "Steel02"),
        ("8", "Concrete01", False, 3, "Steel02"),
        ("1", "Concrete01", True, 3, "Steel02"),
        ("1", "Concrete04", False, 2, "Steel02"),
        ("8", "Concrete04", True, 2, "Steel02"),
        ("1", "Concrete04", False, 3, "Steel02"),
        ("8", "Concrete04", True, 3, "Steel02"),
    ]
    + [
        (threads, "Concrete04", False, dimension, steel)
        for threads, dimension in (("1", 2), ("8", 3))
        for steel in STEEL_PARAMS
    ],
)
def test_fiber_history_layout_recorder_bytes(
    tmp_path, threads, concrete, thermal, dimension, steel
):
    case = tmp_path / "rc.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/gen_synthetic_case.py"),
            f"rc_frame{dimension}d",
            "--bays",
            "1",
            "--bays-z",
            "1",
            "--stories",
            "1",
            "--steps",
            "12",
            "--system",
            "SparseSYM",
            "--output",
            str(case),
        ],
        check=True,
    )
    model = json.loads(case.read_text())
    for material in model["materials"]:
        if material["type"] == "Steel02" and steel != "Steel02":
            material["type"] = steel
            material["params"] = STEEL_PARAMS[steel]
        if material["type"] != "Concrete02":
            continue
        params = material["params"]
        if concrete == "Concrete01":
            material["type"] = concrete
            for key in ("rat", "ft", "Ets"):
                del params[key]
        elif concrete == "Concrete04":
            material["type"] = concrete
            material["params"] = {
                "fpc": params["fpc"],
                "epsc0": params["epsc0"],
                "epscu": params["epscu"],
                "Ec": 2 * params["fpc"] / params["epsc0"],
            }
    element = model["elements"][0]["id"]
    recorder_materials = [1, 3]
    if thermal and concrete == "Concrete04":
        # Place a wrapped patch between flat patches in the scalar fiber order.
        model["materials"].append(
            {"id": 4, "type": "MinMax", "params": {"material": 2, "min": -0.05}}
        )
        model["sections"][0]["params"]["patches"][1]["material"] = 4
        recorder_materials.append(4)
    if thermal:
        model["elements"][0]["thermal"] = True
        model["analysis"]["stages"][0].setdefault("element_loads", []).append(
            {
                "element": element,
                "type": "beamThermal",
                "locations": [-100.0, 100.0],
                "temperatures": [16.0, 58.0],
            }
        )
    for material in recorder_materials:
        model["recorders"].append(
            {
                "type": "section_fiber_stress_strain",
                "elements": [element],
                "section": 1,
                "fiber_y": 0.0,
                "fiber_material": material,
                "output": f"fiber_{material}",
            }
        )
    case.write_text(json.dumps(model))
    recorders = []
    flat_settings = ("0", "1") if concrete == "Concrete04" else ("1",)
    for layout in ("0", "1"):
        for flat in flat_settings:
            output = tmp_path / f"{layout}_{flat}"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/run_strut_case.py"),
                    "--input",
                    str(case),
                    "--output",
                    str(output),
                    "--backend",
                    "cpu",
                ],
                cwd=ROOT,
                env=dict(
                    os.environ,
                    STRUT_THREADS=threads,
                    STRUT_FIBER_DEFER_HISTORY=layout,
                    STRUT_FIBER_FLAT_HISTORY=flat,
                ),
                check=True,
            )
            recorders.append({p.name: p.read_bytes() for p in output.glob("*.out")})
    for material in recorder_materials:
        assert recorders[0][f"fiber_{material}_ele{element}_sec1.out"]
    assert all(output == recorders[0] for output in recorders[1:])
