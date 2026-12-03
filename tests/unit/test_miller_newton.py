import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("options", "iterations"),
    [("", [36, 1]), ("-increment initial -iterate current -maxDim 1", [36, 38])],
)
def test_miller_newton_uses_only_the_increment_tangent(tmp_path, options, iterations):
    script = tmp_path / "miller.tcl"
    script.write_text(
        f"""
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
uniaxialMaterial Steel01 1 10 100 .5
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Linear 1
pattern Plain 1 1 {{load 2 15}}
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 100
algorithm MillerNewton {options}
integrator LoadControl 1
analysis Static
foreach n {{1 2}} {{
    puts "ROW [analyze 1] [nodeDisp 2 1] [testIter]"
}}
"""
    )

    def rows(command):
        proc = subprocess.run(command, capture_output=True, text=True, check=True)
        return [
            [float(value) for value in line.split()[1:]]
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("ROW ")
        ]

    expected = rows([opensees_executable(), script])
    assert [row[0] for row in expected] == [0, 0]
    assert [row[2] for row in expected] == iterations
    assert [row[1] for row in expected] == pytest.approx([0.2, 0.5])
    actual = rows(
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
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)
