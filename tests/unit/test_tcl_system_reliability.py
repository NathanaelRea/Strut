import re
import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


def test_tcl_system_reliability_algorithms(tmp_path):
    script = tmp_path / "system.tcl"
    # Keep the three component normals independent in rank. With only two
    # input RVs, MVN can encounter a zero-variance conditional distribution and
    # stop after five zero intersection weights, depending on its time seed.
    script.write_text(
        """model basic -ndm 2 -ndf 2
reliability
randomVariable 1 normal -mean 0 -stdv 1
randomVariable 2 normal -mean 0 -stdv 1
randomVariable 3 normal -mean 0 -stdv 1
parameter 11 randomVariable 1
parameter 12 randomVariable 2
parameter 13 randomVariable 3
performanceFunction 8 {1.1-$par(11)-0.3*$par(12)}
performanceFunction 2 {1.5-0.2*$par(11)-$par(12)}
performanceFunction 5 {1.9-$par(11)+0.7*$par(12)-0.8*$par(13)}
cutset 90 8 -2
cutset 11 5
functionEvaluator Tcl
gradientEvaluator FiniteDifference
reliabilityConvergenceCheck Standard
searchDirection iHLRF
stepSizeRule Fixed -stepSize 1
probabilityTransformation AllIndependent
findDesignPoint StepSearch -maxNumIter 30
runFORMAnalysis form.out
foreach method {PCM IPCM MVN SCIS} {
    foreach system {allInParallel allInSeries cutsets} {
        runSystemAnalysis "$method-$system.out" $method $system -Nmax 30000 -tol 0.000001
    }
}
foreach method {PCM IPCM MVN SCIS} {
    foreach system {allInParallel allInSeries} {
        runSystemAnalysis "file-$method-$system.out" $method $system -Nmax 30000 -tol 0.000001 beta.dat rho.dat
    }
}
wipeReliability
if {[llength [info commands runSystemAnalysis]]} {error "system command survived wipeReliability"}
"""
    )

    def run(command, directory):
        directory.mkdir()
        (directory / "beta.dat").write_text("1.1\n1.5\n1.9\n")
        (directory / "rho.dat").write_text("1 0.3 0.2\n0.3 1 0.4\n0.2 0.4 1\n")
        subprocess.run(
            command, cwd=directory, check=True, text=True, capture_output=True
        )
        return {
            path.name: path.read_text()
            for path in directory.glob("*.out")
            if path.name != "form.out"
        }

    def estimate(report):
        line = next(line for line in report.splitlines() if "failure estimate" in line)
        return float(re.search(r"(-?\d+\.\d+e[+-]\d+)", line)[1])

    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    expected = run([pinned, script], tmp_path / "pinned")
    assert len(expected) == 20
    assert estimate(expected["PCM-cutsets.out"]) == pytest.approx(0.169900)
    assert estimate(expected["IPCM-cutsets.out"]) == pytest.approx(0.170812)
    actual = run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--output",
            tmp_path / "output",
            "--replay-mode",
            "live",
        ],
        tmp_path / "native",
    )
    assert actual.keys() == expected.keys()
    for name, reference in expected.items():
        if "MVN" in name or "SCIS" in name:
            absolute = 0.003 if ("Series" in name or "cutsets" in name) else 0.0004
            assert estimate(actual[name]) == pytest.approx(
                estimate(reference), abs=absolute
            )
        elif "Series" in name:
            assert estimate(actual[name]) == estimate(reference)
        else:
            assert actual[name] == reference
