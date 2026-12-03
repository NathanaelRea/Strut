import numpy as np
import pytest

from strut import opensees as ops


def test_single_rank_communication(capfd):
    pinned = pytest.importorskip("openseespy.opensees")
    for module in (pinned, ops):
        assert module.getPID("ignored") == 0
        assert module.getNP("ignored") == 1
        assert module.barrier("ignored") is None
        for values in (("Hello from 0",), (1.0, -2, True), (None,), ([1, 2],)):
            assert module.Bcast(*values) is None
        capfd.readouterr()
        for name, values, warning in (
            ("Bcast", (), "WARNING: need data"),
            ("Bcast", (1.0, "x"), "WARNING: data is string and size must be 1"),
            ("send", (), "WARNING: need send <'-pid' pid> data"),
            ("send", ("-pid",), "WARNING: need pid"),
            ("send", ("-pid", 0, "payload"), "WARNING: invalid pid 0"),
            ("send", ("-pid", 1, "payload"), "WARNING: invalid pid 1"),
            ("send", ("else", 0), "WARNING: -pid is required"),
            ("recv", ("-pid",), "WANRING: need pid"),
            ("recv", ("-pid", "ANY"), "WARNING: ANY pid is no longer available"),
            ("recv", ("-pid", 0), "WARNING: invalid pid 0"),
            ("recv", ("-pid", -1), "WARNING: invalid pid -1"),
            ("recv", ("-pid", 1.0), "WARNING: Invalid pid"),
        ):
            with pytest.raises(module.OpenSeesError, match="See stderr output"):
                getattr(module, name)(*values)
            assert capfd.readouterr().err == warning + "\n"


@pytest.mark.parametrize(
    ("numberer", "handler"),
    [
        ("ParallelPlain", "Plain"),
        ("ParallelRCM", "Plain"),
        ("ParallelPlain", "Transformation"),
        ("ParallelRCM", "Transformation"),
        ("ParallelPlain", "Penalty"),
        ("ParallelRCM", "Penalty"),
    ],
)
def test_single_rank_numberers_in_static_solve(numberer, handler):
    pinned = pytest.importorskip("openseespy.opensees")

    def history(module):
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 2)
        for tag, x in ((10, 0.0), (3, 1.0), (18, 2.0), (7, 3.0), (42, 4.0)):
            module.node(tag, x, 0.0)
            module.fix(tag, int(tag == 10), 1)
        if handler == "Transformation":
            module.equalDOF(7, 42, 1)
        module.uniaxialMaterial("Elastic", 1, 100.0)
        for i, (a, b) in enumerate(((10, 3), (3, 18), (18, 7), (7, 42)), 1):
            module.element("truss", i, a, b, 1.0, 1)
        if handler == "Penalty":
            module.constraints(handler, 1e8, 1e8)
        else:
            module.constraints(handler)
        module.numberer(numberer, "ignored")
        module.system("BandGeneral")
        module.algorithm("Newton")
        module.test("NormDispIncr", 1e-10, 10, 0)
        module.integrator("LoadControl", 1.0)
        module.timeSeries("Linear", 1)
        module.pattern("Plain", 1, 1)
        module.load(42, 10.0, 0.0)
        module.analysis("Static")
        module.initialize()
        tags = [3, 7, 10, 18, 42]
        numbers = [module.systemSize(), *[module.nodeDOFs(tag) for tag in tags]]
        assert module.analyze(1) == 0
        assert numbers == [module.systemSize(), *[module.nodeDOFs(tag) for tag in tags]]
        displacements = [module.nodeDisp(tag, 1) for tag in tags]
        module.wipe()
        return numbers, displacements

    expected, displacement = history(pinned)
    if handler == "Plain":
        assert expected[1] == [3, -1]
        assert expected[-1] == ([2, -1] if numberer == "ParallelPlain" else [0, -1])
    actual, actual_displacement = history(ops)
    assert actual == expected
    np.testing.assert_allclose(
        actual_displacement, displacement, rtol=1e-10, atol=1e-12
    )
