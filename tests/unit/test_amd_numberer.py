import ctypes.util
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_amd_numberer_public_equations_and_loaded_response(tmp_path):
    if ctypes.util.find_library("amd") is None:
        pytest.skip("SuiteSparse AMD shared library unavailable")
    script = tmp_path / "amd.tcl"
    script.write_text(
        """
model basic -ndm 1 -ndf 1
foreach tag {1 2 3 4 5 6} {node $tag 0}
fix 1 1
uniaxialMaterial Elastic 1 20
foreach {tag a b} {1 1 4 2 4 2 3 4 6 4 4 3 5 3 5 6 2 5} {
    element zeroLength $tag $a $b -mat 1 -dir 1
}
timeSeries Linear 1
pattern Plain 1 1 {load 5 1; load 6 2}
constraints Plain
system BandGeneral
numberer AMD -unused-option
algorithm Linear
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "AMD model did not solve"}
foreach tag {1 2 3 4 5 6} {puts "ROW [nodeDOFs $tag] [nodeDisp $tag 1]"}
"""
    )

    def rows(command):
        proc = subprocess.run(command, capture_output=True, text=True, check=True)
        return [
            [float(value) for value in line.split()[1:]]
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("ROW ")
        ]

    pinned = opensees_executable()
    expected = rows([pinned, script])
    assert [row[0] for row in expected] == [-1, 4, 2, 1, 3, 0]
    assert [row[1] for row in expected] == pytest.approx(
        [0, 0.175, 0.175, 0.15, 0.2, 0.25]
    )
    native = rows(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "native",
        ]
    )
    np.testing.assert_allclose(native, expected, atol=1e-12, rtol=1e-12)
