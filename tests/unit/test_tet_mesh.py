import pytest


def _mesh(ops, kind):
    ops.model("basic", "-ndm", 3, "-ndf", 3)
    points = [(0, 0, 0), (2, 0, 0), (0, 2, 0), (0.2, 0.3, 2), (0.5, 0.5, -2)]
    for tag, point in enumerate(points, 1):
        ops.node(tag, *point)
    facets = ((1, 2, 4), (2, 3, 4), (3, 1, 4), (1, 2, 5), (2, 3, 5), (3, 1, 5))
    edges = {}
    for tag, facet in enumerate(facets, 11):
        line_tags = []
        for a, b in zip(facet, (*facet[1:], facet[0]), strict=True):
            key = tuple(sorted((a, b)))
            if key not in edges:
                edges[key] = len(edges) + 1
                ops.mesh("line", edges[key], 2, a, b, 0, 3, 2.4)
            line_tags.append(edges[key])
        ops.mesh("tri", tag, 3, *line_tags, 0, 3, 4)
    ops.nDMaterial("ElasticIsotropic", 1, 1000, 0.25, 1)
    properties = (1,) if kind == "FourNodeTetrahedron" else (1, 0.001, 0, 0, -9.81)
    ops.mesh("tet", 19, 6, *range(11, 17), -1, 3, 4, kind, *properties)


def test_loaded_tet_mesh():
    import openseespy.opensees as pinned
    import strut.opensees as native

    def run(ops):
        ops.wipe()
        try:
            _mesh(ops, "FourNodeTetrahedron")
            cells = sorted(
                tuple(sorted(ops.eleNodes(i))) for i in ops.getEleTags("-mesh", 19)
            )
            assert cells == [(1, 2, 3, 4), (1, 2, 3, 5)]
            for tag in (1, 2, 3):
                ops.fix(tag, 1, 1, 1)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(4, 0, 0, 5)
            ops.load(5, 0, 0, -9)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Linear")
            ops.integrator("LoadControl", 1)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            return ops.nodeDisp(4, 3), ops.nodeDisp(5, 3)
        finally:
            ops.wipe()

    expected = run(pinned)
    assert expected == pytest.approx((0.0125, -0.0225))
    assert run(native) == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("kind", ["FourNodeTetrahedron", "PFEMElementBubble"])
def test_spatial_remesh_pressure_nodes_and_alpha(kind):
    import openseespy.opensees as pinned
    import strut.opensees as native

    def run(ops):
        ops.wipe()
        try:
            _mesh(ops, kind)

            def observe():
                tags = ops.getEleTags("-mesh", 19)
                cells = sorted(tuple(sorted(ops.eleNodes(i))) for i in tags)
                return ops.getNodeTags(), tags, cells

            initial = observe()
            ops.remesh(0.01)
            rejected = observe()
            ops.remesh(-1)
            return initial, rejected, observe()
        finally:
            ops.wipe()

    expected = run(pinned)
    assert expected[1][0] == list(range(1, 11))
    assert expected[0][1:] == expected[1][1:]
    assert expected[1] == expected[2]
    assert run(native) == expected
