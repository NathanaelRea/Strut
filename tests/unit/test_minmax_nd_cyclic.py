"""Exercise the nD MinMax wrapper through the OpenSeesPy frontend."""

import numpy as np
import pytest


def _run_cyclic(ops, directory, dimensions, axis):
    directory.mkdir()
    coords = [(0, 0), (1, 0), (1, 1), (0, 1)]
    if dimensions == 3:
        coords = [(x, y, z) for z in (0, 1) for x, y in coords]
    ops.wipe()
    try:
        ops.model("basic", "-ndm", dimensions, "-ndf", dimensions)
        moving = []
        for tag, coord in enumerate(coords, 1):
            ops.node(tag, *coord)
            fixity = [1] * dimensions
            if coord[axis - 1]:
                fixity[axis - 1] = 0
                moving.append(tag)
            ops.fix(tag, *fixity)
        lead, *followers = moving
        for tag in followers:
            ops.equalDOF(lead, tag, axis)

        ops.nDMaterial("ElasticIsotropic3D", 1, 3000.0, 0.2)
        ops.nDMaterial("MinMax", 2, 1, "-min", -0.001, "-max", 0.001)
        if dimensions == 3:
            ops.element("stdBrick", 1, *range(1, 9), 2, 0.0, 0.0, 0.0)
        else:
            ops.element("quad", 1, 1, 2, 3, 4, 1.0, "PlaneStress", 2)
        for name in ("strain", "stress"):
            ops.recorder(
                "Element",
                "-file",
                str(directory / name),
                "-precision",
                16,
                "-ele",
                1,
                "material",
                1,
                name,
            )
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(lead, *(float(dof == axis) for dof in range(1, dimensions + 1)))
        ops.constraints("Transformation")
        ops.numberer("RCM")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1.0e-12, 15)
        ops.algorithm("Newton")
        ops.integrator("DisplacementControl", lead, axis, 0.0004)
        ops.analysis("Static")

        history = []
        for direction in (1, 1, 1, -1, -1, -1, -1, -1, -1):
            ops.integrator("DisplacementControl", lead, axis, direction * 0.0004)
            assert ops.analyze(1) == 0
            history.append([ops.nodeDisp(lead, axis), ops.getLoadFactor(1)])
    finally:
        ops.wipe()
    return np.column_stack(
        (history, np.loadtxt(directory / "strain"), np.loadtxt(directory / "stress"))
    )


@pytest.mark.parametrize(("dimensions", "axis"), [(2, 1), (3, 1), (3, 3)])
def test_minmax_nd_cyclic(tmp_path, dimensions, axis):
    reference = pytest.importorskip("openseespy.opensees")
    native = pytest.importorskip("strut.opensees", exc_type=ImportError)
    expected = _run_cyclic(reference, tmp_path / "reference", dimensions, axis)
    actual = _run_cyclic(native, tmp_path / "native", dimensions, axis)
    assert actual == pytest.approx(expected, rel=1.0e-9, abs=1.0e-11)
    if axis == 1:
        assert actual[2:, 1] == pytest.approx(np.zeros(7), abs=1.0e-11)
        assert actual[2:, 2] == pytest.approx(np.full(7, 0.0008), abs=1.0e-11)
    else:
        assert actual[2, 1] == pytest.approx(4.0, abs=1.0e-11)
        assert actual[2, 4] == pytest.approx(0.0012, abs=1.0e-11)
