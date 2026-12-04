import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_concrete_ec_thermal_axial_cycles(tmp_path):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "concrete_ec_thermal.tcl"
    script.write_text("""model testUniaxial
uniaxialMaterial ConcreteECThermal 1 -30 -0.0025 -5 -0.025 0.1 3 150
uniaxialTest 1
foreach {strain temp} {
    0 0 0.00008 100 0.0002 400 0.028 700 0.009 300
    -0.0012 0 -0.0025 0 -0.006 150 -0.025 350 -0.03 710
    -0.024 500 -0.015 250 -0.006 100 0.0003 0 0.015 0 0.03 0 -0.04 0
} {
    strainUniaxialTest $strain $temp
    puts "ROW $strain $temp [stressUniaxialTest] [tangUniaxialTest]"
}
""")

    def read_rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == 17
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-9,
        atol=1e-10,
    )
