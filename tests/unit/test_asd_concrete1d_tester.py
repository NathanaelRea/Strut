import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_asd_concrete1d.tcl"
STRAINS = "0 .00004 .00009 .00016 .00024 .00037 .00027 .00012 .00021 .0003 .00052 .00085 .00058 .00036 .00008 -.00015 -.00047 -.00085 -.0014 -.002 -.0026 -.0018 -.0012 -.0005 .00014 .00049 .00022 -.00054 -.0013 -.0022 -.0035 -.0049 -.0068 -.0045 -.0015 .00095 .0013 .00073 -.0017 -.0048 -.0076 .0003"


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_asd_concrete1d_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = [
        line
        for line in FIXTURE.read_text().splitlines()
        if line.startswith("uniaxialMaterial ASDConcrete1D ")
    ]
    script = tmp_path / "asd_concrete1d.tcl"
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
        rtol=1e-6,
        atol=1e-6,
    )
