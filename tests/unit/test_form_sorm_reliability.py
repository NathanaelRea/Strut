import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = [
    2.9999996176203494,
    0.0013498997262797463,
    0.9999999940305153,
    -0.00010926559061347617,
    0.09999985895256547,
    3.0429757184845405,
    0.0011712561699682305,
]
TCL_MODEL = """
model basic -ndm 2 -ndf 2
reliability
randomVariable 9 normal -mean 0 -stdv 1
randomVariable 2 normal -mean 0 -stdv 1 -startPoint 1
parameter 11 randomVariable 9
parameter 14 randomVariable 2
performanceFunction 8 {3-$par(11)+0.05*$par(14)*$par(14)}
functionEvaluator Tcl
gradientEvaluator FiniteDifference -pert 9
reliabilityConvergenceCheck Standard -e1 1e-3 -e2 1e-3 -print 0
searchDirection iHLRF
stepSizeRule Fixed -stepSize 1
probabilityTransformation AllIndependent
findDesignPoint StepSearch -maxNumIter 40
runFORMAnalysis {FORM_PATH} -relSens 0
findCurvatures firstPrincipal
runSORMAnalysis {SORM_PATH}
puts "VALUES $betaFORM(8) $pfFORM(8) $alphaFORM(8,9) $alphaFORM(8,2) $curvatureFORM(8) $betaSORM(8) $pfSORM(8)"
"""


def test_form_sorm_tcl(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")

    def run(command, name):
        form = tmp_path / f"{name}-form.out"
        sorm = tmp_path / f"{name}-sorm.out"
        script = tmp_path / f"{name}.tcl"
        script.write_text(
            TCL_MODEL.replace("FORM_PATH", str(form)).replace("SORM_PATH", str(sorm))
        )
        proc = subprocess.run(
            command(script), cwd=tmp_path, text=True, capture_output=True, check=True
        )
        rows = [
            [float(value) for value in line.split()[1:]]
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("VALUES ")
        ]
        return rows, (form.read_text(), sorm.read_text())

    expected, reports = run(lambda path: [pinned, path], "pinned")
    assert "Number of steps: ................................... 6" in reports[0]
    assert "21" in reports[0]
    actual, actual_reports = run(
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
    np.testing.assert_allclose(expected, [REFERENCE], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    assert actual_reports == reports


@pytest.mark.parametrize(
    "curvature",
    [
        ("firstPrincipal",),
        ("bySearchAlgorithm", 2),
        ("bySearchAlgorithm", 0),
        ("bySearchAlgorithm",),
    ],
)
def test_form_sorm_python(tmp_path, monkeypatch, curvature):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    monkeypatch.chdir(tmp_path)

    def evaluate(ops, stem):
        ops.wipeReliability()
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        first = 9 if curvature == ("firstPrincipal",) else 1
        ops.randomVariable(first, "normal", "-mean", 0, "-stdv", 1)
        ops.randomVariable(2, "normal", "-mean", 0, "-stdv", 1, "-startPoint", 1)
        ops.parameter(11, "randomVariable", first)
        ops.parameter(14, "randomVariable", 2)
        ops.performanceFunction(8, "3-par[11]+0.05*par[14]*par[14]")
        ops.functionEvaluator("Python")
        ops.gradientEvaluator("FiniteDifference", "-pert", 9)
        ops.reliabilityConvergenceCheck(
            "Standard", "-e1", 1e-3, "-e2", 1e-3, "-print", 0
        )
        ops.searchDirection("iHLRF")
        ops.stepSizeRule("Fixed", "-stepSize", 1)
        ops.probabilityTransformation("AllIndependent")
        ops.findDesignPoint("StepSearch", "-maxNumIter", 40)
        ops.runFORMAnalysis(f"{stem}-form.out", "-relSens", 0)
        ops.findCurvatures(*curvature)
        ops.runSORMAnalysis(f"{stem}-sorm.out")
        response = [
            ops.betaFORM[8],
            ops.pfFORM[8],
            ops.alphaFORM[8, first],
            ops.alphaFORM[8, 2],
            ops.curvatureFORM[8],
            ops.betaSORM[8],
            ops.pfSORM[8],
        ]
        ops.wipeReliability()
        ops.wipe()
        return response

    expected = evaluate(pinned, "pinned")
    ref = list(REFERENCE)
    if curvature[0] == "bySearchAlgorithm":
        ref[-2:] = [8.04184458076847, 0.0] if curvature[1:] == (2,) else ref[:2]
    np.testing.assert_allclose(expected, ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        evaluate(strut, "strut"), expected, rtol=1e-10, atol=1e-12
    )
    for kind in ("form", "sorm"):
        assert (
            Path(f"strut-{kind}.out").read_text()
            == Path(f"pinned-{kind}.out").read_text()
        )


def _search_configuration(ops, stem, variant, iterations):
    ops.wipeReliability()
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.randomVariable(1, "normal", "-mean", 0, "-stdv", 1)
    ops.parameter(1, "randomVariable", 1)
    ops.performanceFunction(1, "3-par[1]")
    ops.functionEvaluator("Python")
    ops.gradientEvaluator("FiniteDifference")
    ops.reliabilityConvergenceCheck("Standard", "-e1", 1e-6, "-e2", 1e-6, "-print", 0)
    ops.probabilityTransformation("AllIndependent")
    if variant == "projection":
        ops.rootFinding("Secant", "-maxIter", 2, "-tol", 0.001, "-maxStepLength", 1.0)
        ops.stepSizeRule("Fixed", "-stepSize", 1.0)
        ops.searchDirection("GradientProjection")
    else:
        if variant == "polak":
            ops.searchDirection("PolakHe")
            ops.meritFunctionCheck("PolakHe", "-factor", 0.5)
        else:
            ops.searchDirection("iHLRF")
            ops.meritFunctionCheck(
                "AdkZhang", "-multi", 2.0, "-add", 10.0, "-factor", 0.5
            )
        ops.stepSizeRule("Armijo", "-maxNum", 2, "-base", 0.5, "-initial", 0.2, 0)
    ops.findDesignPoint("StepSearch", "-maxNumIter", iterations)
    ops.runFORMAnalysis(f"{stem}-form.out")
    values = [ops.betaFORM[1], ops.pfFORM[1], ops.designPointUFORM[1, 1]]
    return values


@pytest.mark.parametrize(
    ("variant", "iterations", "expected_beta"),
    [
        ("armijo", 5, 2.6647453308108093),
        ("polak", 5, 0.9843749999998916),
        ("projection", 2, 2.0),
    ],
)
def test_form_search_configuration_python(
    tmp_path, monkeypatch, variant, iterations, expected_beta
):
    import strut.opensees as strut

    monkeypatch.chdir(tmp_path)

    # The pinned PolakHe direction and merit checker share an object. Its
    # wipeReliability cleanup can delete it twice. Isolate each oracle run.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, os, runpy, sys; from pathlib import Path; "
            "import openseespy.opensees as ops; "
            "sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[2])); "
            "run = runpy.run_path(sys.argv[1])['_search_configuration']; "
            "values = run(ops, 'pinned', sys.argv[2], int(sys.argv[3])); "
            "Path('expected.json').write_text(json.dumps(values)); os._exit(0)",
            str(Path(__file__).resolve()),
            variant,
            str(iterations),
        ],
        check=True,
    )
    expected = json.loads(Path("expected.json").read_text())
    assert expected[0] == pytest.approx(expected_beta, rel=1e-10)
    np.testing.assert_allclose(
        _search_configuration(strut, "strut", variant, iterations),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )
