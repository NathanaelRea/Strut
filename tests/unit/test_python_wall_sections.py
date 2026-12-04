import numpy as np
import pytest

from strut import opensees as ops


@pytest.mark.parametrize(
    ("kind", "class_name"),
    [
        ("MVLEM", "FiberSection2d"),
        ("SFIMVLEM", "NDFiberSection2d"),
        ("SFI_MVLEM", "NDFiberSection2d"),
    ],
)
def test_python_mvlem_sections_in_beam_history(kind, class_name):
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module):
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 3)
        module.uniaxialMaterial("Steel01", 1, 5.0, 100.0, 0.04)
        module.uniaxialMaterial("Elastic", 2, 30.0)
        module.nDMaterial("ElasticIsotropic", 3, 80.0, 0.2)
        common = (1, 3, "-thick", 0.2, 0.25, 0.3, "-width", 0.3, 0.6, 0.4)
        if kind == "MVLEM":
            module.section(
                kind,
                *common,
                "-rho",
                0.02,
                0.06,
                0.1,
                "-matConcrete",
                2,
                2,
                2,
                "-matSteel",
                1,
                1,
                1,
            )
        else:
            module.section(kind, *common, "-mat", 3, 3, 3)
        assert module.classType("section", 1) == class_name
        module.node(1, 0.0, 0.0)
        module.node(2, 1.0, 0.0)
        module.fix(1, 1, 1, 1)
        module.geomTransf("Linear", 1)
        module.beamIntegration("Lobatto", 1, 1, 3)
        module.element("forceBeamColumn", 1, 1, 2, 1, 1)
        module.timeSeries(
            "Path", 1, "-dt", 1.0, "-values", 0, 0.5, 1, 0.5, 0, -0.5, -1, -0.5, 0
        )
        module.pattern("Plain", 1, 1)
        module.load(2, 1.0, -0.35, 0.25)
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.algorithm("Newton")
        module.test("NormDispIncr", 1e-10, 30, 0)
        module.integrator("LoadControl", 1.0)
        module.analysis("Static")
        rows = []
        for _ in range(8):
            assert module.analyze(1) == 0
            rows.append(
                module.nodeDisp(2)
                + module.sectionForce(1, 1)
                + module.sectionDeformation(1, 1)
            )
        module.wipe()
        return np.array(rows)

    expected = run(pinned)
    if kind == "MVLEM":
        assert abs(expected[3, 0]) > 0.005
    else:
        assert expected[1, 5] == pytest.approx(0.35)
        assert expected[5, 5] == pytest.approx(-0.35)
    np.testing.assert_allclose(run(ops), expected, rtol=1e-7, atol=1e-9)


def test_python_isolator_2spring_section_spelling():
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module):
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 3)
        module.node(1, 0.0, 0.0)
        module.node(2, 0.0, 0.0)
        module.fix(1, 1, 1, 1)
        module.fix(2, 0, 0, 1)
        module.section(
            "Isolator2spring", 1, 1e-9, 1200.0, 7.0, 95.0, 15000.0, 0.42, 320.0, 20.0
        )
        assert module.classType("section", 1) == "UnknownMovableObject"
        module.element("zeroLengthSection", 1, 1, 2, 1)
        module.timeSeries(
            "Path", 1, "-dt", 1.0, "-values", 0, 0.5, 1, 0.5, 0, -0.5, -1, -0.5, 0
        )
        module.pattern("Plain", 1, 1)
        module.load(2, 5.0, -17.0, 0.0)
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.algorithm("Newton")
        module.test("NormDispIncr", 1e-8, 50, 0)
        module.integrator("LoadControl", 1.0)
        module.analysis("Static")
        rows = []
        for _ in range(8):
            assert module.analyze(1) == 0
            rows.append(module.nodeDisp(2) + module.eleResponse(1, "section", "force"))
        module.wipe()
        return np.array(rows)

    expected = run(pinned)
    assert expected[1, 0] > 0.0 > expected[5, 0]
    np.testing.assert_allclose(run(ops), expected, rtol=1e-6, atol=1e-8)
