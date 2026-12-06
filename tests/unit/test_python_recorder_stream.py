import importlib

import pytest


def _configure(ops, path, *, envelope=False, close_on_write=False):
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0)
    ops.node(2, 1)
    ops.fix(1, 1)
    ops.uniaxialMaterial("Elastic", 1, 100)
    ops.element("truss", 1, 1, 2, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 10)
    tag = ops.recorder(
        "EnvelopeNode" if envelope else "Node",
        "-file",
        str(path),
        *(["-closeOnWrite"] if close_on_write else []),
        "-node",
        2,
        "-dof",
        1,
        "disp",
    )
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1)
    ops.analysis("Static")
    return tag


def test_recorder_commit_and_flush_across_temporary_solver(tmp_path):
    import strut.opensees as ops

    path = tmp_path / "rows.out"
    try:
        tag = _configure(ops, path)
        ops.record()
        assert path.read_bytes() == b"0\n"
        assert ops.analyze(1) == 0
        assert path.read_bytes() == b"0\n0.1\n"
        ops.remove("recorder", tag)
        assert ops.analyze(1) == 0
        assert path.read_bytes() == b"0\n0.1\n"
    finally:
        ops.wipe()


def test_recorder_loop_and_batch_have_identical_bytes(tmp_path):
    import strut.opensees as ops

    loop = tmp_path / "loop.out"
    batch = tmp_path / "batch.out"
    try:
        _configure(ops, loop)
        for _ in range(3):
            assert ops.analyze(1) == 0
        _configure(ops, batch)
        assert ops.analyze(3) == 0
        ops.remove("recorders")
        assert batch.read_bytes() == loop.read_bytes() == b"0.1\n0.2\n0.3\n"
    finally:
        ops.wipe()


def test_recorder_keeps_open_file_after_path_replacement(tmp_path):
    import strut.opensees as ops

    path = tmp_path / "rows.out"
    original = tmp_path / "original.out"
    try:
        _configure(ops, path)
        assert ops.analyze(1) == 0
        path.rename(original)
        path.write_bytes(b"replacement\n")
        assert ops.analyze(1) == 0
        assert original.read_bytes() == b"0.1\n0.2\n"
        assert path.read_bytes() == b"replacement\n"
        original.write_bytes(b"")
        assert ops.analyze(1) == 0
        assert original.read_bytes() == b"\0" * 8 + b"0.3\n"
    finally:
        ops.wipe()


@pytest.mark.parametrize("engine", ["strut.opensees", "openseespy.opensees"])
def test_close_on_write_reopens_path_after_replacement(tmp_path, engine):
    # DataFileStream with -closeOnWrite reopens the pathname in append mode
    # for every row, so a replaced file gets the next rows and a truncated
    # file gets no zero-filled gap.
    ops = importlib.import_module(engine)
    path = tmp_path / "rows.out"
    original = tmp_path / "original.out"
    try:
        _configure(ops, path, close_on_write=True)
        assert ops.analyze(1) == 0
        path.rename(original)
        path.write_bytes(b"replacement\n")
        assert ops.analyze(1) == 0
        assert original.read_bytes() == b"0.1\n"
        assert path.read_bytes() == b"replacement\n0.2\n"
        path.write_bytes(b"")
        assert ops.analyze(1) == 0
        assert path.read_bytes() == b"0.3\n"
    finally:
        ops.wipe()


def test_envelope_flush_rewrites_three_rows(tmp_path):
    import strut.opensees as ops

    path = tmp_path / "envelope.out"
    try:
        _configure(ops, path, envelope=True)
        assert ops.analyze(1) == 0
        assert path.read_bytes() == b"0.1\n0.1\n0.1\n"
        assert ops.analyze(2) == 0
        ops.wipe()
        assert path.read_bytes() == b"0.1\n0.3\n0.3\n"
    finally:
        ops.wipe()


def test_cadence_survives_record_before_analysis_and_removal(tmp_path):
    import strut.opensees as ops

    path = tmp_path / "sparse.out"
    try:
        tag = _configure(ops, tmp_path / "ordinary.out")
        ops.recorder(
            "Node", "-file", str(path), "-time", "-dT", 2, "-node", 2, "-dof", 1, "disp"
        )
        ops.record()
        ops.remove("recorder", tag)
        assert ops.analyze(1) == 0
        assert path.read_bytes() == b"0 0\n"
        assert ops.analyze(3) == 0
        assert path.read_bytes() == b"0 0\n2 0.2\n4 0.4\n"
    finally:
        ops.wipe()
