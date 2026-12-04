import numpy as np
import pytest


def thermal_plate_history(ops):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        for tag, (x, y) in enumerate([(0, 0), (2, 0), (2, 1), (0, 1)], 1):
            ops.node(tag, x, y, 0.0)
        for tag in [1, 4]:
            ops.fix(tag, 1, 1, 1, 1, 1, 1)
        ops.nDMaterial(
            "ElasticIsotropicThermal", 1, 210000.0, 0.3, 0.1, 1.2e-5, "-SteelSoft"
        )
        ops.nDMaterial("PlateFiberMaterialThermal", 2, 1)
        ops.section("PlateFiberThermal", 1, 2, 0.1)
        ops.element("ShellMITC4Thermal", 1, 1, 2, 3, 4, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.eleLoad("-ele", 1, "-type", "-shellThermal", 60.0, -0.05, 470.0, 0.05)
        ops.constraints("Plain")
        ops.numberer("RCM")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-10, 40)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.08)
        ops.analysis("Static")
        rows = []
        for _ in range(12):
            assert ops.analyze(1) == 0
            rows.append(ops.nodeDisp(3) + ops.eleResponse(1, "forces"))
        return np.array(rows)
    finally:
        ops.wipe()


def test_python_thermal_shell_numeric_temperature_profile():
    reference = pytest.importorskip("openseespy.opensees")
    strut = pytest.importorskip("strut.opensees", exc_type=ImportError)
    expected = thermal_plate_history(reference)
    actual = thermal_plate_history(strut)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
