import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("surface", "capacities"),
    [
        ("Orbison2D", "100 170"),
        ("Attalla2D", "100 170"),
        ("ElTawil2D", "100 0 170 -170"),
    ],
)
@pytest.mark.parametrize("commit_interval", [1, 3])
def test_yield_section_under_combined_reversals(
    tmp_path, commit_interval, surface, capacities
):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "orbison.tcl"
    script.write_text(
        """model sectionTest COMMIT_INTERVAL
plasticMaterial multiLinearKp 4 0 0.2 2000 2000
plasticMaterial multiLinearKp 5 0 0.2 2500 2500
ysEvolutionModel null 10 1 1
ysEvolutionModel isotropic2D01 11 0.1 4 5
yieldSurface_BC SURFACE 20 CAPACITIES 10
yieldSurface_BC SURFACE 21 CAPACITIES 11
section YS_Section2D01 31 2000 4 1 20
section YS_Section2D01 32 2000 4 1 21
section YS_Section2D02 33 2000 4 1 .25 21
foreach tag {31 32 33} {
  sectionTest $tag
  foreach {p m} {0 0 -.004 .03 -.004 .08 -.006 .10 -.006 .12 -.006 .08 -.003 -.04 -.005 -.09 -.005 -.13 -.003 -.09 -.002 .04 -.004 .15} {
     strainSectionTest $p $m
     puts "ROW $tag $p $m [stressSectionTest] [tangSectionTest]"
  }
}
""".replace("COMMIT_INTERVAL", str(commit_interval))
        .replace("SURFACE", surface)
        .replace("CAPACITIES", capacities)
    )

    def response(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).replace("\a", "").splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == 36
        return np.asarray(rows, dtype=float)

    expected = response([reference, script])
    actual = response(
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
