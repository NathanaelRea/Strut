import numpy as np
import pytest


def test_python_fosm_reanalyzes_live_structure(tmp_path):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def evaluate(ops, output):
        ops.wipeReliability()
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0, 0)
        ops.node(2, 1, 0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 20)
        ops.element("truss", 1, 1, 2, 1, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 0, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-12, 20)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 1)
        ops.analysis("Static")
        ops.randomVariable(3, "normal", "-mean", 10, "-stdv", 2)
        ops.parameter(11, "randomVariable", 3)
        ops.performanceFunction(4, "100 - ops.nodeDisp(2, 1)")
        ops.functionEvaluator(
            "Python",
            "-file",
            "ops.remove('loadPattern', 1)\n"
            "ops.pattern('Plain', 1, 1)\n"
            "ops.load(2, par[11], 0)\n"
            "assert ops.analyze(1) == 0",
        )
        ops.gradientEvaluator("FiniteDifference", "-pert", 9)
        ops.runFOSMAnalysis(str(output))
        result = [ops.nodeDisp(2, 1), ops.getParamValue(11), ops.performanceFunction(4)]
        ops.wipeReliability()
        ops.wipe()
        return result, output.read_text()

    expected, report = evaluate(pinned, tmp_path / "pinned.txt")
    np.testing.assert_allclose(expected, [0.5001, 10, 99.4999])
    assert "99.5" in report and "0.1" in report
    actual, actual_report = evaluate(strut, tmp_path / "strut.txt")
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)
    assert actual_report == report


@pytest.mark.parametrize("start", ["Zero", "-file"])
def test_python_stochastic_selectors_control_samples(tmp_path, start):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    start_values = tmp_path / "start.txt"
    start_values.write_text("12 8\n")

    def sample(ops, report):
        ops.wipeReliability()
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.randomVariable(9, "normal", "-mean", 10, "-stdv", 2)
        ops.randomVariable(2, "normal", "-mean", 4, "-stdv", 1)
        ops.parameter(11, "randomVariable", 9)
        ops.parameter(14, "randomVariable", 2)
        ops.performanceFunction(8, "par[11]*par[14]")
        ops.performanceFunction(4, "par[11]+2*par[14]")
        ops.functionEvaluator("Python")
        ops.probabilityTransformation("AllIndependent")
        ops.randomNumberGenerator("CStdLib")
        args = (str(start_values),) if start == "-file" else ()
        ops.startPoint(start, *args)
        assert ops.getRVValue(9) == 10
        ops.runImportanceSamplingAnalysis(
            str(report), "-type", "saveGvalues", "-maxNum", 4
        )
        last = [ops.getParamValue(11), ops.getParamValue(14)]
        ops.wipeReliability()
        ops.wipe()
        return last, report.read_text()

    expected, report = sample(pinned, tmp_path / "pinned.txt")
    base = 8 if start == "-file" else 0
    np.testing.assert_allclose(
        expected, [base - 0.8510732967480976, base + 0.7330288874440862]
    )
    assert len(report.splitlines()) == 4
    actual, actual_report = sample(strut, tmp_path / "strut.txt")
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    assert actual_report == report


def test_response_statistics_samples_from_mean(tmp_path):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def sample(ops, report):
        ops.wipeReliability()
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.randomVariable(1, "normal", "-mean", 10, "-stdv", 2, "-startPoint", 20)
            ops.parameter(1, "randomVariable", 1)
            ops.performanceFunction(1, "par[1]")
            ops.functionEvaluator("Python")
            ops.probabilityTransformation("AllIndependent")
            ops.randomNumberGenerator("CStdLib")
            ops.runImportanceSamplingAnalysis(
                str(report),
                "-type",
                "responseStatistics",
                "-maxNum",
                4,
                "-targetCOV",
                1e-12,
            )
            return report.read_text()
        finally:
            ops.wipeReliability()
            ops.wipe()

    expected = sample(pinned, tmp_path / "pinned.txt")
    assert "Estimated mean:" in expected
    assert sample(strut, tmp_path / "strut.txt") == expected
