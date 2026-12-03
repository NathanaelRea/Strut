import numpy as np
import pytest


def analyze_t_beam(ops, factory, nd_concrete):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 1.0, 0.0)
        ops.fix(1, 1, 1, 1)
        for tag, modulus, poisson in [(1, 30000.0, 0.2), (2, 20000.0, 0.3)]:
            if nd_concrete:
                ops.nDMaterial("ElasticIsotropic", tag, modulus, poisson)
            else:
                ops.uniaxialMaterial("Elastic", tag, modulus)
        ops.uniaxialMaterial("Steel01", 3, 95.0, 45000.0, 0.02)
        ops.section(
            factory,
            1,
            1,
            2,
            3,
            0.54,
            0.28,
            0.48,
            0.15,
            0.0012,
            0.001,
            0.03,
            0.035,
            2,
            3,
            3,
            5,
            3,
            5,
        )
        ops.geomTransf("Linear", 1)
        ops.beamIntegration("Lobatto", 1, 1, 5)
        ops.element("dispBeamColumn", 1, 1, 2, 1, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, -0.2, 1.0, 0.0)
        ops.constraints("Plain")
        ops.numberer("RCM")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-10, 40)
        ops.algorithm("Newton")
        ops.integrator("DisplacementControl", 2, 2, 0.0005)
        ops.analysis("Static")

        results = []
        for increment, steps in [(0.0005, 30), (-0.0005, 60)]:
            ops.integrator("DisplacementControl", 2, 2, increment)
            for _ in range(steps):
                assert ops.analyze(1) == 0
                results.append(
                    ops.nodeDisp(2)
                    + ops.eleResponse(1, "section", 1, "force")
                    + ops.eleResponse(1, "section", 1, "deformation")
                )
        return np.array(results)
    finally:
        ops.wipe()


@pytest.mark.parametrize(
    ("factory", "nd_concrete"),
    [("RCTBeamSection2d", True), ("RCTBeamSectionUniMat2d", False)],
)
def test_python_rct_beam_section(factory, nd_concrete):
    reference = pytest.importorskip("openseespy.opensees")
    strut = pytest.importorskip("strut.opensees", exc_type=ImportError)
    expected = analyze_t_beam(reference, factory, nd_concrete)
    actual = analyze_t_beam(strut, factory, nd_concrete)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
