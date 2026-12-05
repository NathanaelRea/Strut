import numpy as np
import pytest


def _history(ops, directory, kind):
    directory.mkdir()
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 1.0, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.mass(2, 1.0, 1.0)
        ops.uniaxialMaterial("Elastic", 1, 10.0)
        ops.element("truss", 1, 1, 2, 1.0, 1)
        raw = directory / "disp.out"
        periodic = directory / "force.out"
        ops.recorder(
            "Node",
            "-file",
            str(raw),
            "-closeOnWrite",
            "-time",
            "-node",
            2,
            "-dof",
            1,
            "disp",
        )
        ops.recorder(
            "Element",
            "-file",
            str(periodic),
            "-closeOnWrite",
            "-time",
            "-dT",
            0.5,
            "-ele",
            1,
            "force",
        )
        result = []

        def sample():
            result.append((np.loadtxt(raw, ndmin=2), np.loadtxt(periodic, ndmin=2)))

        assert ops.record() is None
        sample()
        # The initial recorder sample must leave the model open for definition.
        ops.node(3, 1.0, 2.0)
        ops.fix(3, 1, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1.0, 0.0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.algorithm("Newton")
        if kind == "Static":
            ops.integrator("LoadControl", 0.25)
        else:
            ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis(kind)
        assert ops.initialize() is None
        assert ops.nodeDOFs(2) == [0, -1]
        assert ops.systemSize() == 1
        sample()
        assert ops.record() is None
        sample()
        for _ in range(4):
            assert ops.analyze(1, *([0.25] if kind == "Transient" else [])) == 0
            sample()
            assert ops.record() is None
            sample()
        return result
    finally:
        ops.wipe()


@pytest.mark.parametrize("kind", ["Static", "Transient"])
def test_explicit_initial_and_committed_recorder_rows(tmp_path, kind):
    from openseespy import opensees as reference

    from strut import opensees as actual

    expected = _history(reference, tmp_path / "reference", kind)
    obtained = _history(actual, tmp_path / "actual", kind)
    assert len(obtained) == len(expected)
    for state, pinned in zip(obtained, expected, strict=True):
        for data, ref in zip(state, pinned, strict=True):
            np.testing.assert_allclose(data, ref, rtol=2e-6, atol=1e-8)


def test_reuse_recorder_path_after_removal(tmp_path, monkeypatch):
    from strut import opensees as ops

    history = tmp_path / "disp.out"
    other = tmp_path / "other.out"
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 1.0, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 10.0)
        ops.element("truss", 1, 1, 2, 1.0, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1.0, 0.0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 0.5)
        ops.analysis("Static")
        spec = ("-time", "-node", 2, "-dof", 1, "disp")
        tag = ops.recorder("Node", "-file", str(history), *spec)
        ops.recorder("Node", "-file", str(other), *spec)
        assert ops.analyze(1) == 0
        (scratch,) = tmp_path.glob("strut-python-*")
        sources = sorted(scratch.glob("*.out"))
        sources[0].unlink()
        sources[1].write_bytes(b"")
        assert ops.analyze(1) == 0
        assert ops.remove("recorder", tag) is None
        assert history.read_bytes() == b"0.5 0.05\n1 0.1\n"

        ops.recorder("Node", "-file", str(history), *spec)
        assert history.read_bytes() == b""
        ops.integrator("LoadControl", 0.25)
        assert ops.analyze(1) == 0
        assert ops.remove("recorders") is None
        assert history.read_bytes() == b"1.25 0.125\n"
        assert other.read_bytes() == b"0.5 0.05\n1 0.1\n1.25 0.125\n"
    finally:
        ops.wipe()
