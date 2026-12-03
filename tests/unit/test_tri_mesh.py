import pytest


@pytest.mark.parametrize("kind", ["tri31", "PFEMElementBubble"])
def test_concave_tri_mesh_and_remesh(kind):
    import openseespy.opensees as pinned
    import strut.opensees as native

    def sample(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            points = [(0, 0), (2, 0), (2, 2), (1, 0.7), (0, 2)]
            for tag, coordinates in enumerate(points, 1):
                ops.node(tag, *coordinates)
            for tag in range(1, 6):
                ops.mesh("line", tag, 2, tag, tag % 5 + 1, 1, 2, 1.8)
            ops.nDMaterial("ElasticIsotropic", 1, 1000, 0.25, 1)
            material = (
                (1, "PlaneStress", 1) if kind == "tri31" else (1, 0.001, 0, -9.81)
            )
            ops.mesh("tri", 6, 5, 2, 1, 5, 4, 3, -1, 2, 3, kind, *material)

            def observe():
                tags = ops.getEleTags("-mesh", 6)
                connectivity = sorted(tuple(sorted(ops.eleNodes(tag))) for tag in tags)
                return ops.getNodeTags(), tags, connectivity

            initial = observe()
            assert ops.getNodeTags("-mesh", 6) == list(range(1, 6))
            ops.remesh(-1)
            return initial, observe()
        finally:
            ops.wipe()

    expected = sample(pinned)
    assert expected[0][1] == [1, 2, 3]
    assert expected[1][0] == list(range(1, 11))
    assert expected[1][1] == [1, 2, 3, 4]
    assert sample(native) == expected
