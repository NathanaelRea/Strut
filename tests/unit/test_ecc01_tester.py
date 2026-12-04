import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_ecc01_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "axial_cycles.tcl"
    script.write_text(
        """model testUniaxial COMMIT_INTERVAL
uniaxialMaterial ECC01 1 3.5 .0002 5.2 .015 .03 -31.0 -.0024 -.007 1.4 1.8 1.4 1.7 .45 .4
uniaxialTest 1
foreach eps {0 .00008 .0002 -.0001 .0005 .002 .008 .006 .0064 .004 .003 .005 .002 .0001 -.001 -.0018 -.0008 -.001 -.0014 -.0003 .016 .019 .017 .0178 .012 .009 .016 .021 .025 .028 .030 .031 .029 .012 .005 -.0032 -.0038 -.005 -.004 -.0035 -.0041 -.0032 -.002 -.001 -.009 -.01 .035 .021} {
    strainUniaxialTest $eps
    puts "ROW $eps [stressUniaxialTest] [tangUniaxialTest]"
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
        atol=1e-7,
    )
