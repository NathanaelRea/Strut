import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_thermal_steel_axial_cycles(tmp_path):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "thermal_steel_axial.tcl"
    script.write_text("""model testUniaxial
foreach {name id coefficients} {
    Steel02Thermal 1 {300 200000 .02}
    Steel02Thermal 2 {300 200000 .02 15 .925 .15}
    Steel02Thermal 3 {300 200000 .02 18 .925 .15 .01 1 .02 1}
    Steel02Thermal 4 {300 200000 .02 18 .925 .15 .01 1 .02 1 25}
    SteelECThermal 5 {300 200000 .02}
    SteelECThermal 6 {EC3 300 200000 .02}
    SteelECThermal 7 {EC2Nh 300 200000 .02 .01 1 .02 1}
    SteelECThermal 8 {EC2NC 300 200000 .02}
    SteelECThermal 9 {EC2X 300 200000 .02}
    StainlessECThermal 10 {Grade14301 240 195000 550}
    StainlessECThermal 11 {Grade14404 240 195000 550}
    StainlessECThermal 12 {Grade14571 240 195000 550}
    StainlessECThermal 13 {Grade14003 240 195000 550}
    StainlessECThermal 14 {Grade14462 240 195000 550 25}
    StainlessECThermal 15 {Grade14462 240 195000 550 -260}
    StainlessECThermal 16 {Grade14462 240 195000 550 260}
} {
    uniaxialMaterial $name $id {*}$coefficients
    uniaxialTest $id
    foreach {strain temp} {0 0 .001 0 .007 80 .021 280 -.009 700 -.016 450 .012 100 .001 0 -.003 0 .16 0 .185 0 .22 0 .45 0} {
        strainUniaxialTest $strain $temp
        puts "ROW $id $strain $temp [stressUniaxialTest] [tangUniaxialTest]"
    }
}
""")

    def read_rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            row.split()[1:]
            for row in (result.stdout + result.stderr).splitlines()
            if row.startswith("ROW ")
        ]
        assert len(rows) == 16 * 13
        return np.asarray(rows, dtype=float)

    expected = read_rows([reference, script])
    actual = read_rows(
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def test_steel02_thermal_singular_reversal_tcl_reply(tmp_path):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "singular_reversal.tcl"
    script.write_text("""model testUniaxial
uniaxialMaterial Steel02Thermal 1 300 200000 .02 18 .925 .15
uniaxialTest 1
foreach {strain temp} {0 0 .001 0 .007 80 .021 280 -.009 700 -.016 450} {
    strainUniaxialTest $strain $temp
}
puts "ROW [stressUniaxialTest] [tangUniaxialTest]"
""")

    for command in (
        [reference, script],
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"],
    ):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        assert [
            line
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ] == ["ROW -nan -inf"]
