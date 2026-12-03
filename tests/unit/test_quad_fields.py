import numpy as np
import pytest


FIELDS = ("stress", "stresses", "strain", "strains", "stressAtNodes", "stressesAtNodes")


def test_quad_gauss_fields_nodal_extrapolation_and_recorders(tmp_path):
    pinned = pytest.importorskip("openseespy.opensees")
    from strut import opensees

    def run(ops, directory):
        ops.wipe()
        directory.mkdir()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        for tag, xy in enumerate([(0, 0), (2, 0.1), (1.8, 1.2), (-0.15, 0.8)], 1):
            ops.node(tag, *xy)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.nDMaterial("ElasticIsotropic", 1, 1000.0, 0.25)
        ops.element("quad", 1, 1, 2, 3, 4, 1.0, "PlaneStress", 1)
        for field in FIELDS:
            assert ops.eleResponse(1, field) == [0.0] * 12
            ops.recorder(
                "Element",
                "-file",
                str(directory / field),
                "-precision",
                15,
                "-ele",
                1,
                field,
            )
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(3, 10, -2)
        ops.load(4, -1, 3)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("FullGeneral")
        ops.test("NormUnbalance", 1e-11, 8)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 1)
        ops.analysis("Static")
        try:
            assert ops.analyze(1) == 0
            values = {field: ops.eleResponse(1, field) for field in FIELDS}
        finally:
            ops.wipe()

        for field, values_at_step in values.items():
            assert len(values_at_step) == 12
            np.testing.assert_allclose(
                np.loadtxt(directory / field), values_at_step, rtol=1e-12, atol=1e-12
            )
        return values

    expected = run(pinned, tmp_path / "pinned")
    actual = run(opensees, tmp_path / "strut")
    assert np.ptp(np.asarray(expected["stress"])[::3]) > 1.0
    assert expected["stress"] == expected["stresses"]
    assert expected["strain"] == expected["strains"]
    assert expected["stressAtNodes"] == expected["stressesAtNodes"]
    first_row = [1.8660254037844386, -0.5, 0.1339745962155614, -0.5]
    extrapolation = np.asarray([np.roll(first_row, i) for i in range(4)])
    np.testing.assert_allclose(
        np.asarray(expected["stressAtNodes"]).reshape(4, 3),
        extrapolation @ np.asarray(expected["stress"]).reshape(4, 3),
        atol=1e-12,
    )
    for field in FIELDS:
        np.testing.assert_allclose(
            actual[field], expected[field], rtol=1e-10, atol=1e-12
        )
