import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_smooth_ps_concrete_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "smooth_ps_concrete.tcl"
    script.write_text(
        """model testUniaxial COMMIT_INTERVAL
uniaxialMaterial SmoothPSConcrete 1 35 8 30000
uniaxialMaterial SmoothPSConcrete 2 30 7 28000 .0022 .006 .27
uniaxialMaterial SmoothPSConcrete 3 35 20 30000 .002 .008
foreach tag {1 2 3} {
    uniaxialTest $tag
    foreach s {0 .00003 .00002 -.00005 -.00003 -.00009 -.00011 -.000101 -.00009 -.00008 -.00001 .0001 -.00001 -.0003 -.0006 -.00055 -.00056 -.00054 -.0002 0 -.0002 -.00058 -.00065 -.002 -.003 -.006 -.01 -.2 -.19 -.1 -.01 -.003 -.001 -.0005 .001 -.0025 -.005 -.2 -3} {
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
        assert len(rows) == 117
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-9,
        atol=1e-8,
    )
