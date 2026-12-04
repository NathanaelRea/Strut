import numpy as np
import pytest

from strut import opensees as ops


@pytest.mark.parametrize(
    ("kind", "class_tag"),
    [
        ("elasticBeamColumn", 3),
        ("forceBeamColumn", 73),
        ("dispBeamColumn", 62),
        ("timoshenkoBeamColumn", 63),
        ("corotTruss", 14),
    ],
)
def test_mesh_line_builds_a_load_bearing_chain(kind, class_tag):
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module):
        module.wipe()
        ndf = 2 if kind == "corotTruss" else 3
        module.model("basic", "-ndm", 2, "-ndf", ndf)
        for tag, x, y in [(5, 0, 2), (6, 1, 2), (10, 0, 0), (20, 3, 0), (30, 7, 0)]:
            module.node(tag, x, y)
        if ndf == 2:
            module.uniaxialMaterial("Elastic", 1, 100.0)
            section = (1.0, 1)
        else:
            module.geomTransf("Linear", 1)
            if kind == "timoshenkoBeamColumn":
                module.section("Elastic", 1, 100.0, 1.0, 1.0, 40.0, 0.5)
            else:
                module.section("Elastic", 1, 100.0, 1.0, 1.0)
            module.beamIntegration("Lobatto", 1, 1, 3)
            section = (1.0, 100.0, 1.0, 1) if kind == "elasticBeamColumn" else (1, 1)
        module.element(kind, 40, 5, 6, *section)
        assert module.setStartNodeTag(100, "ignored") is None
        assert module.mesh("line", 43, 2, 10, 20, 999, ndf, 1.0, kind, *section) is None
        assert module.getNodeTags("-mesh", 43) == [10, 20, 100, 101]
        assert module.getEleTags("-mesh", 43) == [41, 42, 43]
        assert [module.eleNodes(tag) for tag in range(41, 44)] == [
            [10, 100],
            [100, 101],
            [101, 20],
        ]
        assert module.getEleClassTags(41) == [class_tag]
        assert module.nodeCoord(100) == [1.0, 0.0]
        assert module.nodeCoord(101) == [2.0, 0.0]

        module.setStartNodeTag(500)
        module.mesh("line", 44, 2, 20, 30, 0, ndf, 2.0)
        module.setStartNodeTag(0)
        module.mesh("line", 45, 2, 20, 30, 0, ndf, 1.5)
        assert module.getNodeTags("-mesh", 45, 44, 43) == [
            10,
            20,
            30,
            100,
            101,
            500,
            501,
            502,
        ]
        assert module.getEleTags("-mesh", 44) == []
        assert module.getEleTags(43) == []
        assert module.getNodeTags(43) == []
        for tag in (5, 6, 10, 30, 500, 501, 502):
            module.fix(tag, *([1] * ndf))
        if ndf == 2:
            for tag in (20, 100, 101):
                module.fix(tag, 0, 1)
        module.timeSeries("Linear", 1)
        module.pattern("Plain", 1, 1)
        module.load(20, *([2.0, 0.0] if ndf == 2 else [0.0, -2.0, 0.0]))
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.algorithm("Newton")
        module.test("NormDispIncr", 1e-10, 10, 0)
        module.integrator("LoadControl", 1.0)
        module.analysis("Static")
        assert module.analyze(1) == 0
        displacements = [module.nodeDisp(tag) for tag in (100, 101, 20)]

        module.setStartNodeTag(800)
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 2)
        module.node(1, 0.0, 0.0)
        module.node(2, 3.0, 0.0)
        module.mesh("line", 43, 2, 1, 2, 0, 2, 1.0)
        assert module.getNodeTags("-mesh", 43) == [1, 2, 800, 801]
        assert module.getEleTags("-mesh", 43) == []
        module.wipe()
        module.setStartNodeTag(1)
        return displacements

    expected = run(pinned)
    tip = expected[-1][0 if kind == "corotTruss" else 1]
    expected_tip = {"corotTruss": 0.06, "timoshenkoBeamColumn": -0.48}.get(kind, -0.18)
    assert tip == pytest.approx(expected_tip)
    np.testing.assert_allclose(run(ops), expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    ("dimension", "top", "count"),
    [(2, False, 7), (2, True, 8), (3, False, 25), (3, True, 26)],
)
def test_mesh_flume_walls(dimension, top, count):
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module):
        module.wipe()
        module.model("basic", "-ndm", dimension, "-ndf", dimension)
        module.setStartNodeTag(300)
        module.mesh(
            "flume",
            31,
            0,
            dimension,
            *([1.25] * dimension),
            *([2.25] * dimension),
            1.0,
            *(["-top"] if top else []),
        )
        tags = list(range(300, 300 + count))
        assert module.getNodeTags("-mesh", 31) == tags
        assert module.getEleTags("-mesh", 31) == []
        points = [module.nodeCoord(tag) for tag in tags]
        module.wipe()
        module.setStartNodeTag(1)
        return points

    assert run(ops) == run(pinned)


def test_mesh_line_uses_trial_positions_and_rounds_segment_count():
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module):
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 2)
        module.node(1, 0.0, 0.0)
        module.node(2, 1.4, 0.0)
        module.node(3, 1.7, 0.0)
        module.setNodeDisp(2, 1, 0.2)
        module.mesh("line", 31, 3, 1, 2, 3, 0, 2, 1.0)
        assert module.getNodeTags("-mesh", 31) == [1, 2, 3, 4]
        assert module.getEleTags("-mesh", 31) == []
        result = module.nodeCoord(4)
        module.wipe()
        return result

    np.testing.assert_allclose(run(pinned), [0.8, 0.0])
    np.testing.assert_allclose(run(ops), [0.8, 0.0])
