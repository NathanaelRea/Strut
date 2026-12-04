import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_sprofilespd_keeps_single_precision(tmp_path):
    script = tmp_path / "profile.tcl"
    template = """
model basic -ndm 1 -ndf 1
foreach n {1 2 3} {node $n 0}
fix 1 1
uniaxialMaterial Elastic 1 21.1217
uniaxialMaterial Elastic 2 56.1234
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 2 3 -mat 2 -dir 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 .12345679; load 3 .7654321}
constraints Plain
numberer Plain
system SYSTEM
algorithm Linear
integrator LoadControl 1
analysis Static
puts "ROW [analyze 1] [nodeDisp 2 1] [nodeDisp 3 1]"
"""

    def run(command, system):
        script.write_text(template.replace("SYSTEM", system))
        proc = subprocess.run(command, capture_output=True, text=True, check=True)
        row = next(
            line
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("ROW ")
        )
        return [float(value) for value in row.split()[1:]]

    pinned = opensees_executable()
    expected = run([pinned, script], "SProfileSPD")
    double = run([pinned, script], "ProfileSPD")
    assert expected == pytest.approx(
        [0, 0.04208415746688843, 0.05572253465652466], abs=1e-12
    )
    assert max(abs(a - b) for a, b in zip(expected, double, strict=True)) > 1e-9
    native = run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "native",
        ],
        "SProfileSPD",
    )
    assert native == pytest.approx(expected, rel=1e-10, abs=1e-12)
