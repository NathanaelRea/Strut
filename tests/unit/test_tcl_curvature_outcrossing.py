import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("dimension", [2, 3])
def test_tcl_fitted_curvatures_and_outcrossing(tmp_path, dimension):
    if dimension == 3:
        extra = (
            "randomVariable 3 normal -mean 1 -stdv 0.8 -startPoint 1.2\n"
            "parameter 13 randomVariable 3\n"
        )
        expression = (
            "8-$par(11)-$par(12)-$par(13)+0.03*$par(12)*$par(12)"
            "-0.025*$par(11)*$par(13)+0.06*$par(13)*$par(13)"
        )
    else:
        extra = ""
        expression = "7-$par(11)-$par(12)+0.03*$par(12)*$par(12)"
    script = tmp_path / "curvature.tcl"
    script.write_text(
        """model basic -ndm 2 -ndf 2
reliability
randomVariable 1 normal -mean 2 -stdv 1 -startPoint 2.2
randomVariable 2 normal -mean 3 -stdv 2 -startPoint 3.4
parameter 11 randomVariable 1
parameter 12 randomVariable 2
"""
        + extra
        + f"performanceFunction 1 {{{expression}}}\n"
        + """functionEvaluator Tcl
gradientEvaluator FiniteDifference
hessianEvaluator FiniteDifference -pert 500 -check
probabilityTransformation AllIndependent
searchDirection iHLRF
stepSizeRule Fixed -stepSize 1
reliabilityConvergenceCheck Standard
findDesignPoint StepSearch -maxNumIter 30
computeHessian -FDM -file hess.out -designPoint dp.dat
computeHessian -file empty.out -designpoint dp.dat
runFORMAnalysis form.out
findCurvatures curvatureFitting
runSORMAnalysis fitting.out
findCurvatures bySearchAlgorithm 2
runSORMAnalysis search.out
runOutCrossingAnalysis cross.out -results 1 2 1 1 -littleDt 0.1
runOutCrossingAnalysis koo.out -results 1 3 1 1 -littleDt 0.1 -Koo
runOutCrossingAnalysis two.out -results 1 3 1 1 -littleDt 0.1 -twoSearches -useFirstDesignPoint
wipeReliability
puts "LIFECYCLE [llength [info commands computeHessian]] [llength [info commands hessianEvaluator]] [llength [info commands runOutCrossingAnalysis]]"
"""
    )

    def run(command, directory):
        directory.mkdir()
        (directory / "dp.dat").write_text("1.0\n" * dimension)
        completed = subprocess.run(
            command, cwd=directory, check=True, text=True, capture_output=True
        )
        console = completed.stdout + completed.stderr
        assert [
            line for line in console.splitlines() if line.startswith("LIFECYCLE ")
        ] == ["LIFECYCLE 0 0 0"]
        return {
            name: (directory / f"{name}.out").read_text()
            for name in ("hess", "empty", "fitting", "search", "cross", "koo", "two")
        }

    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    expected = run([pinned, script], tmp_path / "pinned")
    assert expected["hess"] == "\n" * dimension
    assert expected["empty"] == ""
    assert (
        f"Number of principal curvatures used: ............... {dimension - 1}"
        in expected["fitting"]
    )
    assert "curvatures used: ............... 2" in expected["search"]
    assert "pf2:..0 " in expected["search"]
    if dimension == 2:
        assert ".. 1.2723" in expected["fitting"]
        assert "..0.10163" in expected["fitting"]
        assert expected["cross"].count("1.05708e+00") == 2
        assert expected["two"].count("1.05708e+00") == 3
    else:
        assert ".. 1.2064" in expected["fitting"]
        assert "..0.11383" in expected["fitting"]
    assert expected["koo"].count("nan") == 8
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
    # The sign bit of the indeterminate Koo results has no numerical meaning.
    actual["koo"] = actual["koo"].replace("-nan", "nan ")
    expected["koo"] = expected["koo"].replace("-nan", "nan ")
    assert actual == expected
