import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
DEFINITIONS = "uniaxialMaterial Elastic 1 1600\nuniaxialMaterial ASDSteel1D 2 198000 420 660 .07 -buckling .29 .009 -slip 1 -implex"
STRAINS = "0 .0015 .003 .008 .015 .028 .019 .012 .004 -.006 -.017 -.029 -.048 -.035 -.021 -.009 .002 .016 .031 .046 .067 .09 .062 .037 .004 -.029 -.066 -.083 -.06 -.035 -.002 .022 .048 .08 .12 .085 .023 -.04 -.08 -.018 .059 .10"


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_asd_steel1d_buckling_slip_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "asd_steel1d_buckling_slip.tcl"
    script.write_text(
        f"model testUniaxial {commit_interval}\n"
        + DEFINITIONS
        + f"""
foreach tag {{2}} {{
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
        assert len(rows) == len(STRAINS.split())
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-6,
        atol=1e-6,
    )
