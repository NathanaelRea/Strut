import numpy as np
import pytest

from strut import opensees as ops


@pytest.mark.parametrize("element", ["tri31", "quad", "stdQuad"])
def test_mesh_quad_generates_continuum_elements(element):
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module):
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 2)
        for tag, x, y in ((0, 0, 0), (1, 3, 0), (3, 3, 2), (2, 0, 2)):
            module.node(tag, x, y)
        module.setStartNodeTag(10)
        module.mesh("line", 3, 2, 0, 2, 1, 2, 1.0)
        module.setStartNodeTag(20)
        module.mesh("line", 4, 2, 1, 3, 1, 2, 1.0)
        module.setStartNodeTag(30)
        module.mesh("line", 1, 2, 0, 1, 1, 2, 1.0)
        module.mesh("line", 2, 2, 2, 3, 1, 2, 1.0)
        module.setStartNodeTag(50)
        module.nDMaterial("ElasticIsotropic", 1, 3000.0, 0.3)
        module.mesh(
            "quad", 5, 4, 1, 4, 2, 3, 1, 2, 0.25, element, 1.0, "PlaneStress", 1
        )
        assert module.getNodeTags("-mesh", 5) == [
            0,
            1,
            2,
            3,
            10,
            20,
            30,
            31,
            32,
            33,
            50,
            51,
        ]
        assert module.nodeCoord(50) == [1.0, 1.0]
        assert module.nodeCoord(51) == [2.0, 1.0]
        triangles = element == "tri31"
        tags = list(range(1, 13 if triangles else 7))
        assert module.getEleTags("-mesh", 5) == tags
        expected = (
            [[0, 30, 50], [0, 50, 10]]
            if triangles
            else [[0, 30, 50, 10], [10, 50, 32, 2]]
        )
        assert [module.eleNodes(tag) for tag in [1, 2]] == expected

        module.fix(0, 1, 1)
        module.fix(2, 1, 1)
        module.constraints("Transformation")
        module.numberer("ParallelPlain")
        module.system("Mumps")
        module.algorithm("Newton")
        module.test("NormDispIncr", 1e-10, 10, 0)
        module.integrator("LoadControl", 1.0)
        module.timeSeries("Linear", 1)
        module.pattern("Plain", 1, 1)
        module.load(3, 0.0, -1.0)
        module.analysis("Static")
        assert module.analyze(1) == 0
        displacement = [module.nodeDisp(tag) for tag in (1, 3, 50, 51)]
        module.wipe()
        module.setStartNodeTag(1)
        return displacement

    expected = run(pinned)
    assert expected[1][1] < 0.0
    np.testing.assert_allclose(run(ops), expected, rtol=1e-9, atol=1e-12)
