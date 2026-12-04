import numpy as np
import pytest


def test_nine_four_quadup_material_recorder_accepts_point_tokens(tmp_path):
    pinned = pytest.importorskip("openseespy.opensees")
    from strut import opensees

    specs = {
        "point1_numeric": ("material", 1, "stress", True),
        "point1_text": ("material", "1", "stress", True),
        "point2_text": ("material", "2", "stress", True),
        "point2_prefix": ("integrPoint", " +2suffix", "stress", True),
        "point9_strain": ("material", "9", "strain", True),
        "zero": ("material", "0", "stress", True),
        "above_last": ("material", "10", "stress", True),
        "malformed": ("material", "invalid", "stress", False),
        "negative": ("material", "-1", "stress", False),
    }

    def run(ops, directory):
        ops.wipe()
        directory.mkdir()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        for tag, xy in enumerate([(0, 0), (2, 0), (2, 1.5), (0, 1.5)], 1):
            ops.node(tag, *xy)
            ops.fix(tag, int(tag < 3), int(tag < 3), 1)
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        for tag, xy in enumerate(
            [(1, 0), (2, 0.75), (1, 1.5), (0, 0.75), (1, 0.75)], 5
        ):
            ops.node(tag, *xy)
        ops.fix(5, 1, 1)
        ops.nDMaterial("ElasticIsotropic", 1, 10000.0, 0.25, 1.8)
        ops.element("9_4_QuadUP", 1, *range(1, 10), 1.0, 1, 10000.0, 1.0, 0.01, 0.01)
        try:
            for name, (kind, point, quantity, time) in specs.items():
                flags = ["-time"] if time else []
                tag = ops.recorder(
                    "Element",
                    "-file",
                    str(directory / name),
                    "-precision",
                    14,
                    *flags,
                    "-ele",
                    1,
                    kind,
                    point,
                    quantity,
                )
                assert tag >= 0
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(3, 10.0, -50.0, 0.0)
            ops.load(7, 15.0, -20.0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("FullGeneral")
            ops.test("NormUnbalance", 1e-9, 12)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 0.5)
            ops.analysis("Static")
            assert ops.analyze(2) == 0
            ops.remove("recorders")
        finally:
            ops.wipe()
        return {name: (directory / name).read_text().split() for name in specs}

    expected = run(pinned, tmp_path / "pinned")
    actual = run(opensees, tmp_path / "strut")
    assert expected["point1_numeric"] == expected["point1_text"]
    assert expected["point2_prefix"] == expected["point2_text"]
    assert expected["point1_text"] != expected["point2_text"]
    assert len(expected["point9_strain"]) == 8
    assert expected["zero"] == expected["above_last"] == ["0.5", "1"]
    assert expected["negative"] == expected["malformed"] == []
    for name in specs:
        np.testing.assert_allclose(
            list(map(float, actual[name])),
            list(map(float, expected[name])),
            atol=1e-12,
            rtol=1e-10,
        )
