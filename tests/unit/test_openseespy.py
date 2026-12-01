import inspect

import numpy as np
import pytest

ops = pytest.importorskip("strut.opensees", exc_type=ImportError)


@pytest.fixture(autouse=True)
def basic_model():
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    yield
    ops.wipe()


def test_numeric_arguments_and_recovery(capsys):
    assert ops.node(np.int64(1), np.float32(1.5), True) is None
    assert ops.nodeCoord(1) == [1.5, 1.0]
    for tag in (2.0, "2", 2**100, np.uint64(2**63)):
        with pytest.raises(ops.OpenSeesError, match="^See stderr output$"):
            ops.node(tag, 0, 0)
    with pytest.raises(ops.OpenSeesError, match="^See stderr output$"):
        ops.node(2, "1.5", 0)
    with pytest.raises(ops.OpenSeesError, match="^See stderr output$"):
        ops.timeSeries("\ud800", 1)
    assert ops.node(2, 0, 0) is None
    assert ops.getNodeTags() == [1, 2]
    assert "node:" in capsys.readouterr().err


@pytest.mark.parametrize("container", [list, tuple])
def test_path_series_arguments(container):
    samples = container([np.float32(0.0), True, 2.0])
    assert ops.timeSeries(" Path ", 1, "-dt", 0.1, "-values", samples) is None
    assert ops.pattern("Plain", 1, 1) is None
    assert type(ops.getLoadFactor(1)) is float


def test_nested_cycle_is_a_python_error():
    samples = []
    samples.append(samples)
    with pytest.raises(ops.OpenSeesError):
        ops.timeSeries("Path", 1, "-dt", 0.1, "-values", samples)
    assert ops.timeSeries("Path", 1, "-dt", 0.1, "-values", [0.0, 1.0]) is None


def test_node_and_element_query_types():
    assert ops.getNodeTags() == []
    assert ops.getEleTags() == []
    ops.node(1, 0, 0)
    ops.node(2, 1.5, 0)
    ops.mass(2, 4, 0)
    ops.uniaxialMaterial("Elastic", 1, 100)
    ops.element("truss", 1, 1, 2, 1, 1)
    assert ops.getNDM() == [2] and type(ops.getNDM()[0]) is int
    assert ops.getNDF(2) == [2] and type(ops.getNDF(2)[0]) is int
    assert ops.eleNodes(1) == [1, 2] and type(ops.eleNodes(1)[0]) is int
    assert ops.getEleTags() == [1] and type(ops.getEleTags()[0]) is int
    assert ops.getNumElements() == [1]
    for command in (
        ops.nodeCoord,
        ops.nodeMass,
        ops.nodeDisp,
        ops.nodeReaction,
        ops.nodeVel,
        ops.nodeAccel,
    ):
        vector = command(2)
        assert type(vector) is list and all(type(value) is float for value in vector)
        assert type(command(2, 1)) is float
    assert ops.nodeMass(2) == [4.0, 0.0]
    assert ops.eleResponse(1, "unknown") == []
    with pytest.raises(ops.OpenSeesError):
        ops.eleForce(1, 5)
    assert type(ops.getTime()) is float
    ops.wipe()
    assert ops.getNDM() == [2]
    assert ops.getNDF() == [2]
    assert ops.getTime() == 0.0
    assert ops.getNodeTags() == []


def test_public_inventory_and_unsupported_command(capsys):
    reference = pytest.importorskip("openseespy.opensees")
    names = {
        name
        for name, obj in vars(reference).items()
        if not name.startswith("_") and inspect.isbuiltin(obj)
    }
    assert set(ops.__all__) == names | {"OpenSeesError"}
    assert all(inspect.isfunction(getattr(ops, name)) for name in names)
    with pytest.raises(ops.OpenSeesError, match="^See stderr output$") as error:
        ops.mesh("line", 1)
    assert type(error.value).__module__ == "opensees"
    assert capsys.readouterr().err == "unsupported in strut: mesh\n"


def static_truss():
    ops.node(1, 0, 0)
    ops.node(2, 1, 0)
    ops.fix(1, 1, 1)
    ops.fix(2, 0, 1)
    ops.uniaxialMaterial("Elastic", 1, 12)
    ops.element("truss", 1, 1, 2, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1, 0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1)
    ops.analysis("Static")


def test_recorder_uses_requested_filename_and_precision(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    static_truss()
    tag = ops.recorder(
        "Node",
        "-file",
        "history.dat",
        "-precision",
        3,
        "-time",
        "-node",
        2,
        "-dof",
        1,
        "disp",
    )
    status = ops.analyze(1)
    assert type(status) is type(tag) is int
    assert status == 0
    assert ops.wipe() is None
    assert (tmp_path / "history.dat").read_text().split() == ["1", "0.0833"]
    assert list(tmp_path.iterdir()) == [tmp_path / "history.dat"]


def test_load_const_before_analysis_freezes_zero_factor():
    static_truss()
    assert ops.loadConst("-time", 0.25) is None
    assert ops.getTime() == 0.25
    assert ops.getLoadFactor(1) == 0.0
    assert ops.analyze(1) == 0
    assert ops.getTime() == 1.25
    assert ops.getLoadFactor(1) == 0.0
    assert ops.nodeDisp(2, 1) == 0.0
