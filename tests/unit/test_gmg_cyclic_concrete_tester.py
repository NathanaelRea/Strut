import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
DEFINITIONS = "uniaxialMaterial GMG_CyclicReinforcedConcrete 1 1000 900 12 -10 16 -14 .04 -.045 -100 -90 4 -3 .2 -.22 .8 1.1 .8 1.1 .85 .85 .5 .6 .25 .35 4 120 .2 .2 .2 .15 .18"
STRAINS = "0 .004 .012 .016 .022 .04 .051 .073 .058 .04 .024 .015 .01 -.003 -.014 -.022 -.045 -.063 -.075 -.062 -.045 -.03 -.025 -.018 .004 .016 .033 .055 .071 .042 .02 -.017 -.03 -.06 .035 .068 .095 .121 .15 .20 .23 .15 .05 -.06 -.14 -.24"


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_gmg_cyclic_concrete_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "gmg_cyclic_concrete.tcl"
    script.write_text(
        f"model testUniaxial {commit_interval}\n"
        + DEFINITIONS
        + f"""
foreach tag {{1}} {{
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
        assert len(rows) == len(DEFINITIONS.splitlines()) * len(STRAINS.split())
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-6,
        atol=1e-6,
    )
