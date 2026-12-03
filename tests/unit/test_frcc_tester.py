import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_frcc_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "axial_cycles.tcl"
    script.write_text(
        """model testUniaxial COMMIT_INTERVAL
foreach {name tag args} {
 FRCC 4 {30000 .00012 3.6 .006 5 .02 2 .01 1.2 1.2 1.2 1.2 1.2 1.2 -.002 -32 -.015 1.2 1.2 1.2 1.2 1.2 1.2 3}
} {
 uniaxialMaterial $name $tag {*}$args
 uniaxialTest $tag
 foreach eps {0 -.0002 -.0007 -.0015 -.002 -.004 -.0028 -.0012 .0005 .001 .003 .009 .004 .002 .006 -.003 -.007 -.004 -.002 .0005 .012 .003 -.001 -.014 -.007 .001} {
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
        assert len(rows) == 26
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-9,
        atol=1e-7,
    )
