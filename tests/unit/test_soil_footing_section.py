import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mixed", [False, True])
def test_soil_footing_settlement_rocking_and_shear(tmp_path, mixed):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    early = (
        ".025 .0002 .001 .025 .001 .005 .025 -.002 .01"
        if mixed
        else (".025 0 .001 .025 0 .005 .025 0 .01")
    )
    script = tmp_path / "soil_footing_tester.tcl"
    script.write_text(
        """model sectionTest 1
section SoilFootingSection2d 1 2 1000 4 20000 12000 0.6 0.2
sectionTest 1
foreach {p h m} {0 0 0 .025 0 0 EARLY .025 0 .02 .025 0 .04 .025 0 .025 .025 0 -.01 .025 .001 -.01 .025 .008 -.01 .025 -.01 -.01 .050 0 -.01 .10 0 -.01} {
    strainSectionTest $p $h $m
    puts "ROW $p $h $m [stressSectionTest] [tangSectionTest]"
}
""".replace("EARLY", early)
    )

    def response(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == 14
        return np.asarray(rows, dtype=float)

    reference = response([pinned, script])
    actual = response(
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
    )
    np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-8)
