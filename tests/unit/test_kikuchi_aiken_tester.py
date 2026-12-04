import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_kikuchi_aiken_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "axial_cycles.tcl"
    script.write_text(
        """model testUniaxial COMMIT_INTERVAL
foreach {tag type} {1 X0.6 2 X0.6-0MPa 3 X0.4 4 X0.4-0MPa 5 X0.3 6 X0.3-0MPa} {
   uniaxialMaterial KikuchiAikenHDR $tag $type 0.25 0.20 -coGHU 1.05 0.97 1.08 -coMSS 1.06 0.94
}
uniaxialMaterial KikuchiAikenLRB 7 1 0.25 0.20 450000 0.01 9000000 1000000 8 -coKQ 0.97 1.05 -coMSS 1.06 0.94 -T 23
uniaxialMaterial KikuchiAikenLRB 8 1 0.25 0.20 450000 0.01 9000000 1000000 8
foreach tag {1 2 3 4 5 6 7 8} {
    uniaxialTest $tag
    foreach eps {0 .001 .006 .012 .008 -.002 .001 .045 .032 .017 .018 .026 .021 .012 -.003 -.032 -.020 -.031 -.053 -.009 .042 .018 .048 .078 .035 -.058 -.129 -.03 .022 .136 .252 .103 .411 .239 -.022 -.367 -.652 -.123 .045 .223 .802 .091 -.93 -.257 .01 .91 .327} {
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
        assert len(rows) == 376
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-9,
        atol=1e-7,
    )
