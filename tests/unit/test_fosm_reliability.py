from pathlib import Path
import re
import subprocess

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
STRUCTURE = """
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 20
element truss 1 1 2 1 1
timeSeries Linear 1
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 20
algorithm Newton
integrator LoadControl 1
analysis Static
reliability
randomVariable 3 normal -mean 10 -stdv 2
parameter 11 randomVariable 3
proc solveRV {} {
    global par ran
    if {[info exists ran]} {remove loadPattern 1}
    set ran 1
    pattern Plain 1 1 [list load 2 $par(11) 0]
    if {[analyze 1] != 0} {error "structural reliability solve failed"}
}
performanceFunction 4 {100 - [nodeDisp 2 1]}
functionEvaluator Tcl -command solveRV
gradientEvaluator FiniteDifference -pert 9
runFOSMAnalysis {REPORT}
puts "LAST [nodeDisp 2 1] [getParamValue 11] [performanceFunction 4]"
"""
ANALYTIC = """
model basic -ndm 2 -ndf 2
reliability
randomVariable 3 normal -mean 10 -stdv 2
randomVariable 7 normal -mean 4 -stdv 1
parameter 11 randomVariable 3
parameter 14 randomVariable 7
correlate 3 7 .25
performanceFunction 4 {$par(11)+2*$par(14)}
performanceFunction 8 {$par(11)*$par(14)}
functionEvaluator Tcl
gradientEvaluator FiniteDifference -pert 10 -check
runFOSMAnalysis {REPORT}
puts "LAST [getParamValue 11] [getParamValue 14] [performanceFunction 4]"
"""


@pytest.mark.parametrize(
    "script", [STRUCTURE, ANALYTIC], ids=["structural", "analytic"]
)
def test_fosm_tcl_live(script, tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")

    def run(command, name):
        report = tmp_path / f"{name}.out"
        path = tmp_path / f"{name}.tcl"
        path.write_text(script.replace("REPORT", str(report)))
        run = subprocess.run(command(path), text=True, capture_output=True, check=True)
        rows = [
            [float(value) for value in line.split()[1:]]
            for line in (run.stdout + run.stderr).splitlines()
            if line.startswith("LAST ")
        ]
        return rows, report.read_text()

    expected, report = run(lambda path: [pinned, path], "pinned")
    if script == STRUCTURE:
        np.testing.assert_allclose(expected, [[0.5001, 10, 99.4999]])
        expected_means, expected_stdvs = [99.5], [0.1]
    else:
        np.testing.assert_allclose(expected, [[10, 4, 40.01]])
        expected_means, expected_stdvs = [18, 40], [3.1623, 14.2829]
        assert "0.9963167" in report
    for name, values in [
        ("mean", expected_means),
        ("standard deviation", expected_stdvs),
    ]:
        matches = re.findall(rf"Estimated {name}:\s*\.+\s*([\d.e+-]+)", report)
        np.testing.assert_allclose([float(value) for value in matches], values)

    actual, actual_report = run(
        lambda path: [
            find_solver(ROOT),
            "--interactive-tcl",
            path,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "result",
        ],
        "strut",
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
    assert actual_report == report
