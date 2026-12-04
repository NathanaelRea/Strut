import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_saws_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "saws.tcl"
    script.write_text(
        """model testUniaxial COMMIT_INTERVAL
foreach {name tag} {SAWS 1 SAWSMaterial 2} {
    uniaxialMaterial $name $tag 40 2 .12 1000 .05 -.1 .6 .01 .5 1.15
    uniaxialTest $tag
    foreach s {0 .001 .005 .02 .06 .11 .13 .08 .03 0 -.02 -.05 -.13 -.08 -.03 0 .03 .08 .18 .30 .58 .01 .03 -.04} {
        strainUniaxialTest $s
        puts "ROW $tag $s [stressUniaxialTest] [tangUniaxialTest]"
    }
}
""".replace("COMMIT_INTERVAL", str(commit_interval))
    )

    def read_rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == 48
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-9,
        atol=1e-9,
    )
