import pytest


@pytest.mark.parametrize("thickness", [0.0, 0.1])
def test_wide_flange_section_can_discretize_the_web_only(thickness):
    pinned = pytest.importorskip("openseespy.opensees")
    from strut import opensees

    def run(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 3)
            ops.node(1, 0, 0)
            ops.node(2, 2, 0)
            ops.fix(1, 1, 1, 1)
            ops.uniaxialMaterial("Elastic", 1, 1000.0)
            ops.section("WFSection2d", 1, 1, 1.0, 0.1, 0.3, thickness, 20, 0)
            ops.geomTransf("Linear", 1)
            ops.beamIntegration("Legendre", 1, 1, 4)
            ops.element("forceBeamColumn", 1, 1, 2, 1, 1)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 1, -1, 0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("FullGeneral")
            ops.test("NormUnbalance", 1e-12, 10)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 1)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            return ops.nodeDisp(2)
        finally:
            ops.wipe()

    depth = 1.0 - 2 * thickness
    ea = 1000.0 * 0.1 * depth
    ei = ea * depth**2 / 12 * (1 - 1 / 20**2)
    expected = run(pinned)
    assert expected == pytest.approx([2 / ea, -8 / (3 * ei), -2 / ei], abs=1e-12)
    assert run(opensees) == pytest.approx(expected, rel=1e-10, abs=1e-12)
