import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_cast_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "axial_cycles.tcl"
    script.write_text(
        """model testUniaxial COMMIT_INTERVAL
uniaxialMaterial Cast 1 4 150 50 345 200000 500 .02 20 .925 .15 .02 1 .03 1
uniaxialMaterial CastFuse 2 4 150 50 345 200000 500 .02 20 .925 .15 .02 1 .03 1
foreach tag {1 2} {
    uniaxialTest $tag
    set path {0 2 5 11 21 18 7 -3 -10 -6 -9 -17 -25 3 13 30 40 28 9 -8 -33 -42 -23 -7 13 22 33 46 52 27 -37}
    if {$tag == 2} {set path [lmap x $path {expr {-$x}}]}
    foreach eps $path {
        strainUniaxialTest $eps
        puts "ROW $tag $eps [stressUniaxialTest] [tangUniaxialTest]"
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
        assert len(rows) == 62
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-9,
        atol=1e-7,
    )
