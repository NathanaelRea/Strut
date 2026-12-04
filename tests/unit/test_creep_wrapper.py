import numpy as np
import pytest


@pytest.mark.parametrize(
    ("kind", "displacements"),
    [
        (
            "Creep",
            [
                -0.001,
                -0.001,
                -0.0014721144205994076,
                -0.0014721144205994076,
                -0.001750634337013418,
            ],
        ),
        (
            "CreepShrinkageACI209",
            [
                -0.001,
                -0.001,
                -0.0014701082531651441,
                -0.001470108253165144,
                -0.0017229074536342004,
            ],
        ),
    ],
)
def test_live_creep_wrapper_load_history(kind, displacements):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def rows(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0, 0)
        ops.node(2, 1, 0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 1000)
        ops.uniaxialMaterial(kind, 2, 1, 28, -0.0005, 35, 5, 2.3, 0.6, 10, 0)
        ops.element("truss", 1, 1, 2, 1, 2)
        ops.timeSeries("Constant", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, -1, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-12, 30)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 5)
        ops.analysis("Static")
        ops.setTime(23)
        ops.setCreep(0)
        result = []
        for i in range(5):
            if i == 1:
                ops.setCreep(1)
            assert ops.analyze(1) == 0
            (axial_force,) = ops.eleResponse(1, "axialForce")
            assert ops.eleForce(1)[2] == pytest.approx(axial_force)
            assert ops.eleResponse(1, "axialForce") == [axial_force]
            result.append([ops.getTime(), ops.nodeDisp(2, 1), axial_force])
        ops.wipe()
        return result

    expected = np.asarray(rows(pinned))
    np.testing.assert_allclose(expected[:, 1], displacements)
    assert abs(expected[1, 2] + 1) > 0.05
    np.testing.assert_allclose(rows(strut), expected, rtol=1e-9, atol=1e-10)
