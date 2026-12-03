import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_steel_drc.tcl"
STRAINS = (
    "0 .001 -.001 .001 .003 .012 .009 .006 .010 .018 .024 .048 .08 .079 .078 .077 "
    ".072 .055 .040 .050 .060 .043 .02 -.02 -.06 -.04 .005 .038 .093 .16 .20 .15 0 -.04 .033"
)


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_steel_drc_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = [
        line
        for line in FIXTURE.read_text().splitlines()
        if line.startswith("uniaxialMaterial SteelDRC ")
    ]
    script = tmp_path / "steel_drc.tcl"
    script.write_text(
        f"model testUniaxial {commit_interval}\n"
        + "\n".join(definitions)
        + f"""
foreach tag {{1 2 3 4}} {{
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
