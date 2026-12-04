import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_oo_hysteretic.tcl"
STRAINS = "0 .001 -.001 .004 .012 .024 .04 .035 .023 .008 0 -.007 -.015 -.027 -.052 -.063 -.05 -.038 -.017 -.009 -.001 .013 .024 .048 .083 .055 .042 .017 .001 -.009 -.029 -.064 -.075 -.044 -.012 .018 .045 .009 -.02"


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_oo_hysteretic_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = [
        line
        for line in FIXTURE.read_text().splitlines()
        if line.startswith(
            (
                "hystereticBackbone ",
                "unloadingRule ",
                "stiffnessDegradation ",
                "strengthDegradation ",
                "uniaxialMaterial OOHysteretic ",
            )
        )
    ]
    script = tmp_path / "oo_hysteretic.tcl"
    script.write_text(
        f"model testUniaxial {commit_interval}\n"
        + "\n".join(definitions)
        + f"""
foreach tag {{1 2 3 4 5}} {{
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
        assert len(rows) == 5 * len(STRAINS.split())
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-8,
        atol=1e-8,
    )
