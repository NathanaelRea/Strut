import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "threads,concrete,thermal",
    [
        ("1", "Concrete02", False),
        ("8", "Concrete02", False),
        ("1", "Concrete01", False),
        ("8", "Concrete01", False),
        ("1", "Concrete01", True),
    ],
)
def test_fiber_history_layout_recorder_bytes(tmp_path, threads, concrete, thermal):
    case = tmp_path / "rc.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/gen_synthetic_case.py"),
            "rc_frame3d",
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
    if concrete == "Concrete01":
        for material in model["materials"]:
            if material["type"] == "Concrete02":
                material["type"] = "Concrete01"
                for key in ("rat", "ft", "Ets"):
                    del material["params"][key]
    element = model["elements"][0]["id"]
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
    for material in (1, 3):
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
    for layout in ("0", "1"):
        output = tmp_path / layout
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
                os.environ, STRUT_THREADS=threads, STRUT_FIBER_DEFER_HISTORY=layout
            ),
            check=True,
        )
        recorders.append({p.name: p.read_bytes() for p in output.glob("*.out")})
    for material in (1, 3):
        assert recorders[0][f"fiber_{material}_ele{element}_sec1.out"]
    assert recorders[0] == recorders[1]
