import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_sl_model.tcl"
STRAINS = "0 .0008 -.0008 -.002 -.004 .001 .005 .010 .016 .012 .005 -.003 -.013 -.02 -.028 -.042 -.055 -.067 -.058 -.045 -.031 -.020 -.006 .016 .03 .046 .035 .012 -.012 -.046 -.068 -.091 -.104 -.077 -.055 -.022 .014 .046 .076 .050 .020 -.04 -.08 -.12 -.23 -.42 -.5 -.24 .03"


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_sl_model_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = [
        line
        for line in FIXTURE.read_text().splitlines()
        if line.startswith("uniaxialMaterial SLModel ")
    ]
    script = tmp_path / "sl_model.tcl"
    script.write_text(
        f"model testUniaxial {commit_interval}\n"
        + "\n".join(definitions)
        + f"""
foreach tag {{1 2 3}} {{
    uniaxialTest $tag
    foreach strain {{{STRAINS}}} {{
        strainUniaxialTest $strain
        puts "ROW $tag $strain [stressUniaxialTest] [tangUniaxialTest]"
    }}
}}
"""
    )

    def read_rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == len(definitions) * len(STRAINS.split())
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-8,
        atol=1e-8,
    )
