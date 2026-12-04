import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_masonry.tcl"
STRAINS = "0 .00002 .00005 .00009 .00007 .00004 0 -.0002 -.00075 -.0012 -.001 .00003 -.00038 -.0013 -.0018 -.00135 -.00155 -.0021 -.0026 -.0035 -.0032 -.0027 -.0021 -.001 -.0016 -.0022 -.003 -.0046 -.005 -.0061 -.004 -.0021 .00005 .0001 -.001 -.0024 -.0041 -.0063 -.009 -.012 -.0145 -.020 -.009 -.002 .0005"


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_masonry_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = [
        line
        for line in FIXTURE.read_text().splitlines()
        if line.startswith(("uniaxialMaterial Masonry ", "uniaxialMaterial Masonryt "))
    ]
    script = tmp_path / "masonry.tcl"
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
