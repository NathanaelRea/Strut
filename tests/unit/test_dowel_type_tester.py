import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_dowel_type.tcl"
STRAINS = ".001 .004 .011 .025 .041 .07 .09 .077 .06 .033 .004 -.012 -.027 -.046 -.076 -.093 -.077 -.051 -.019 .01 .042 .071 .12 .16 .12 .055 -.02 -.06 -.095 -.13 -.17 -.14 -.08 .05 .09 .185 .28 .31 .35 .25"


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_dowel_type_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = [
        line
        for line in FIXTURE.read_text().splitlines()
        if line.startswith("uniaxialMaterial DowelType ")
    ]
    script = tmp_path / "dowel_type.tcl"
    script.write_text(
        f"model testUniaxial {commit_interval}\n"
        + "\n".join(definitions)
        + f"""
foreach tag {{1 2 3 4 5 6}} {{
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
