import subprocess
from pathlib import Path

import numpy as np

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_concrete_sakai_kawashima_zero_initialized_history(tmp_path):
    script = tmp_path / "sakai.tcl"
    script.write_text("""model testUniaxial
uniaxialMaterial ConcreteSakaiKawashima 1 30000 -30 -.002
uniaxialTest 1
foreach s {0 -.0002 -.0007 -.0015 -.002 -.004 -.0028 -.0012 0 .0005 .001 -.003 -.007 -.004 .0005 -.006 0 0} {
 strainUniaxialTest $s
 puts "ROW $s [stressUniaxialTest] [tangUniaxialTest]"
}
""")
    result = subprocess.run(
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"],
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [
        line.split()[1:]
        for line in (result.stdout + result.stderr).splitlines()
        if line.startswith("ROW ")
    ]
    # Pinned 3.8.0 with its uninitialized committed fields zeroed before the first trial.
    expected = """0 0.0000000000e+00 0.0000000000e+00
-.0002 -5.9405940594e+00 2.9114792667e+04
-.0007 -1.8708240535e+01 2.0892753508e+04
-.0015 -2.8800000000e+01 5.3760000000e+03
-.002 -3.0000000000e+01 0.0000000000e+00
-.004 -2.4000000000e+01 -3.6000000000e+03
-.0028 -2.8378378378e+01 -3.2870708546e+03
-.0012 -2.6470588235e+01 1.0380622837e+04
0 0.0000000000e+00 1.0380622837e+04
.0005 0.0000000000e+00 0.0000000000e+00
.001 0.0000000000e+00 0.0000000000e+00
-.003 -2.7692307692e+01 -3.5502958580e+03
-.007 -1.5849056604e+01 -1.9223923104e+03
-.004 -2.4000000000e+01 -3.6000000000e+03
.0005 0.0000000000e+00 0.0000000000e+00
-.006 -1.8000000000e+01 -2.4000000000e+03
0 0.0000000000e+00 -2.4000000000e+03
0 0.0000000000e+00 -2.4000000000e+03
"""
    np.testing.assert_allclose(
        np.asarray(rows, dtype=float),
        np.asarray([line.split() for line in expected.splitlines()], dtype=float),
        rtol=1e-9,
        atol=1e-7,
    )
