import numpy as np
import pytest

from strut import opensees as ops


@pytest.mark.parametrize(
    ("alias", "material", "values"),
    [
        ("Patch", "ElasticPlaneStress", (300.0, 0.2, 2.0)),
        (
            "SurfacePatch",
            "ElasticOrthotropicPlaneStress",
            (300.0, 400.0, 0.2, 0.23, 100.0, 2.0),
        ),
    ],
)
@pytest.mark.parametrize(
    "geometry",
    [("-nonLinearGeometry", 0), (), ("-nonLinearGeometry", 1)],
    ids=["linear", "default-nonlinear", "explicit-nonlinear"],
)
def test_iga_elastic_plate(alias, material, values, geometry):
    pinned = pytest.importorskip("openseespy.opensees")
    knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    nonlinear = not geometry or geometry[-1] == 1

    def run(module):
        module.wipe()
        module.model("basic", "-ndm", 3, "-ndf", 3)
        module.nDMaterial(material, 1, *values)
        coords = [(x, y, 0.0, 1.0) for y in (0.0, 0.5, 1.0) for x in (0.0, 0.5, 1.0)]
        assert (
            module.IGA(
                alias,
                1,
                10,
                2,
                2,
                3,
                3,
                "-type",
                "KLShell",
                *geometry,
                "-planeStressMatTags",
                1,
                "-gFact",
                0.0,
                0.0,
                0.0,
                "-theta",
                0.0,
                "-thickness",
                0.1,
                "-uKnot",
                *knots,
                "-vKnot",
                *knots,
                "-elementStartTag",
                99,
                "-controlPts",
                *(value for point in coords for value in point),
            )
            is None
        )
        assert module.getNodeTags() == list(range(10, 19))
        assert module.getEleTags() == [1, 2]
        assert module.getNumElements() == [2]
        assert module.getEleClassTags() == [1, 253]
        assert module.getEleClassTags(1) == [1]
        assert module.eleType(1) == "IGASurfacePatch"
        assert module.eleType(2) == "IGAKLShell"
        assert module.eleNodes(1) == []
        assert module.eleNodes(2) == list(range(10, 19))
        assert module.eleResponse(1, "IGAOrder") == [2.0, 2.0]
        assert module.eleResponse(1, "IGAKnot1P") == knots
        assert module.eleResponse(1, "IGAKnot2P") == knots
        assert module.eleResponse(1, "IGAWeight") == []

        right = []
        for node, point in zip(module.getNodeTags(), coords):
            assert module.nodeCoord(node) == list(point[:3])
            x = module.nodeCoord(node, 1)
            module.fix(node, int(x == 0.0), 1, int(not nonlinear or x <= 0.5))
            if x == 1.0:
                right.append(node)
        module.timeSeries("Linear", 1)
        module.pattern("Plain", 1, 1)
        for node in right:
            module.load(node, 1.0, 0.0, -0.008 if nonlinear else 0.0)
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.test("NormDispIncr", 1e-12, 20)
        module.algorithm("Newton")
        module.integrator("LoadControl", 1.0)
        module.analysis("Static")
        assert module.analyze(1) == 0
        result = np.array([module.nodeDisp(node) for node in module.getNodeTags()])
        force = module.eleForce(2)
        assert len(force) == 27
        np.testing.assert_allclose(module.eleResponse(2, "forces"), force)
        module.wipe()
        assert module.getEleTags() == []
        assert module.getNodeTags() == []
        return result, force

    expected_disp, expected_force = run(pinned)
    if nonlinear:
        assert np.max(expected_disp[:, 0]) > 0.08
        assert np.min(expected_disp[:, 2]) < -0.006
        np.testing.assert_allclose(expected_force[8::9], -0.008, atol=1e-10)
    else:
        assert np.max(expected_disp[:, 0]) > 0.09
    actual_disp, actual_force = run(ops)
    np.testing.assert_allclose(actual_disp, expected_disp, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(actual_force, expected_force, rtol=1e-7, atol=1e-8)
