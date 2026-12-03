import numpy as np
import pytest

from strut import opensees as ops


@pytest.mark.parametrize(
    ("kind", "class_name", "class_tag", "use_section"),
    [
        ("elasticBeamColumnWarping", "ElasticBeamWarping3d", 5001, False),
        ("elasticBeamColumnWarping", "ElasticBeamWarping3d", 5001, True),
        ("dispBeamColumnWarping", "DispBeamColumnWarping3d", 641, True),
    ],
)
def test_spatial_warping_beam_reversal(kind, class_name, class_tag, use_section):
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module):
        module.wipe()
        module.model("basic", "-ndm", 3, "-ndf", 7)
        module.node(1, 0.0, 0.0, 0.0)
        module.node(2, 3.0, 0.0, 0.0)
        module.fix(1, 1, 1, 1, 1, 1, 1, 1)
        assert module.getFixedDOFs(1) == list(range(1, 8))
        module.fix(2, 0, 1, 1, 0, 1, 1, 0)
        module.geomTransf("Corotational", 1, 0.0, 0.0, 1.0)
        if kind == "dispBeamColumnWarping":
            module.uniaxialMaterial("Elastic", 1, 500.0)
            module.section("FiberWarping", 1, "-GJ", 40.0)
            assert module.classType("section", 1) == "FiberSectionWarping3d"
            for y in (-0.5, 0.5):
                for z in (-0.5, 0.5):
                    module.fiber(y, z, 0.5, 1, 0.4 * y * z)
            module.beamIntegration("Lobatto", 1, 1, 3)
            module.element(kind, 11, 1, 2, 1, 1)
        elif use_section:
            module.section("Elastic", 1, 500.0, 2.0, 0.2, 0.2, 200.0, 0.2)
            module.element(kind, 11, 1, 2, 1, 1, 45.0)
        else:
            module.element(kind, 11, 1, 2, 2.0, 500.0, 200.0, 0.2, 0.2, 0.2, 1, 0.09)
        assert module.eleType(11) == class_name
        assert module.getEleClassTags(11) == [class_tag]
        module.timeSeries(
            "Path", 1, "-dt", 1.0, "-values", 0.0, 1.0, 2.0, -0.8, -1.4, 0.7, 0.0
        )
        module.pattern("Plain", 1, 1)
        module.load(2, 0.8, 0.0, 0.0, 0.3, 0.0, 0.0, -0.16)
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.test("NormUnbalance", 1e-10, 50)
        module.algorithm("Newton")
        module.integrator("LoadControl", 1.0)
        module.analysis("Static")
        rows = []
        for _ in range(5):
            assert module.analyze(1) == 0
            row = module.nodeDisp(2) + module.eleForce(11)
            if kind == "dispBeamColumnWarping":
                row += module.eleResponse(11, "section", 2, "force")
                row += module.eleResponse(11, "section", 2, "deformation")
            rows.append(row)
        module.wipe()
        return np.array(rows)

    expected = run(pinned)
    assert expected[1, 3] > 0.02
    assert expected[2, 3] < -0.008
    assert expected[1, 6] > 0.003
    assert expected[2, 6] < -0.001
    np.testing.assert_allclose(run(ops), expected, rtol=1e-7, atol=1e-9)
