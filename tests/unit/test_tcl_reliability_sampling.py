import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


def test_tcl_reliability_sampling_and_visualization(tmp_path):
    script = tmp_path / "sampling.tcl"
    script.write_text(
        """model basic -ndm 2 -ndf 2
reliability
randomVariable 1 normal -mean 2 -stdv 1 -startPoint 2.2
randomVariable 2 normal -mean 3 -stdv 2 -startPoint 3.4
parameter 11 randomVariable 1
parameter 12 randomVariable 2
performanceFunction 1 {7-$par(11)-$par(12)+0.03*$par(12)*$par(12)}
functionEvaluator Tcl
gradientEvaluator FiniteDifference
probabilityTransformation AllIndependent
searchDirection iHLRF
stepSizeRule Fixed -stepSize 1
reliabilityConvergenceCheck Standard
findDesignPoint StepSearch -maxNumIter 30
randomNumberGenerator CStdLib -seed 17
runMonteCarloResponseAnalysis -outPutFile mc.out -maxNum 5 -tclFileToRun callback.tcl -seed 7
set fp [open callback.out r]
while {[gets $fp row] >= 0} {puts "CALLBACK $row"}
close $fp
runFORMAnalysis form.out
runGFunVizAnalysis grid-x.out -space x -funSurf function -coords1 1 1 3 3
runGFunVizAnalysis grid-y.out -space y -funSurf function -coords2 1 -1 1 3 2 -1 1 3
runGFunVizAnalysis path.out -space x -funSurf function -file points.dat 3
rootFinding Secant -maxIter 2 -tol 0.001 -maxStepLength 0.1
runGFunVizAnalysis surface-x.out -space x -funSurf surface -dir rv 1 -coords1 2 1 3 3
runGFunVizAnalysis surface-y.out -space y -funSurf surface -dir rv 1 -coords1 2 1 3 3
wipeReliability
puts "LIFECYCLE [llength [info commands runGFunVizAnalysis]] [llength [info commands runMonteCarloResponseAnalysis]]"
"""
    )

    def run(command, directory):
        directory.mkdir()
        (directory / "points.dat").write_text("1 2\n2 3\n3 4\n")
        (directory / "callback.tcl").write_text(
            """set fp [open callback.out a]
puts $fp [format "%.8f %.8f" [getParamValue 11] [getParamValue 12]]
close $fp
"""
        )
        completed = subprocess.run(
            command, cwd=directory, check=True, text=True, capture_output=True
        )
        lines = (completed.stdout + completed.stderr).splitlines()
        assert [line for line in lines if line.startswith("LIFECYCLE ")] == [
            "LIFECYCLE 0 0"
        ]
        reports = {
            name: (directory / f"{name}.out").read_text()
            for name in (
                "mc",
                "grid-x",
                "grid-y",
                "path",
                "surface-x",
                "surface-y",
            )
        }
        reports["callback"] = [
            line.removeprefix("CALLBACK ")
            for line in lines
            if line.startswith("CALLBACK ")
        ]
        return reports

    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    expected = run([pinned, script], tmp_path / "pinned")
    assert [float(value) for value in expected["mc"].split()] == pytest.approx(
        [
            1.9671676477932,
            5.23376215987551,
            2.23421559130748,
            1.41962982612833,
            -0.317930882214689,
            3.07430634419684,
            4.64772695761142,
            -0.706247762776359,
            2.2574007275414,
            -0.190201630823253,
        ]
    )
    assert expected["callback"] == ["2.20000000 3.40000000"] * 5
    value = "-0.00139297 "
    assert expected["grid-x"] == (value + "\n") * 3
    assert expected["grid-y"] == (value * 3 + "\n") * 3
    assert expected["path"] == (value * 3 + "\n") * 2
    assert expected["surface-x"] == expected["surface-y"] == "-nan \n" * 3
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
    assert actual == expected


def test_tcl_importance_sampling_observes_parameter_commands_and_traces(tmp_path):
    script = tmp_path / "sampling.tcl"
    script.write_text(
        """model basic -ndm 2
reliability
randomVariable 1 normal -mean 2 -stdv 1
parameter 11 randomVariable 1
performanceFunction 1 {$par(11)}
functionEvaluator Tcl
probabilityTransformation AllIndependent
randomNumberGenerator CStdLib

set updates 0
proc countUpdate {command operation} {incr ::updates}
trace add execution updateParameter enter countUpdate

set reads 0
set sampled {}
rename getParamValue strutOriginalGetParamValue
proc getParamValue {tag} {
    incr ::reads
    lappend ::sampled [string trim [strutOriginalGetParamValue $tag]]
    return 12.5
}

set writes 0
proc countWrite {array index operation} {incr ::writes}
trace add variable par write countWrite

runImportanceSamplingAnalysis samples.out -type saveGvalues -maxNum 2
puts "COUNTS $updates $reads $writes"
puts "SAMPLED $sampled"
"""
    )
    completed = subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--output",
            tmp_path / "output",
            "--replay-mode",
            "live",
        ],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
    )
    assert "COUNTS 3 2 2" in completed.stdout.splitlines()
    sampled = next(
        line for line in completed.stdout.splitlines() if line.startswith("SAMPLED ")
    )
    assert len({float(value) for value in sampled.split()[1:]}) == 2
    assert [
        float(value) for value in (tmp_path / "samples.out").read_text().split()
    ] == [
        12.5,
        12.5,
    ]
