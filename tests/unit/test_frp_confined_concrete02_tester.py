import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_frp_confined_concrete02.tcl"
STRAINS = "0 .00003 .00007 .00012 .00008 .00005 0 -.0003 -.0008 -.00065 -.00048 -.00071 -.00094 -.0014 -.0011 -.00055 -.00095 -.00129 -.00119 -.0003 .0004 -.00085 -.0015 -.0024 -.0029 -.0026 -.0022 -.00252 -.0032 -.004 -.005 -.0022 -.0038 -.0045 -.0058 -.0068 -.008 -.010 -.011 -.013 -.019 -.008 .0001"


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_frp_confined_concrete02_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = [
        line
        for line in FIXTURE.read_text().splitlines()
        if line.startswith("uniaxialMaterial FRPConfinedConcrete02 ")
    ]
    script = tmp_path / "frp_confined_concrete02.tcl"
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
