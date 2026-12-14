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


def test_block2d_with_nine_geometry_points_limits_quad_elements():
    ops.nDMaterial("ElasticIsotropic", 1, 100, 0.25)
    points = [
        (1, 0, 0),
        (2, 2, 0),
        (3, 2, 2),
        (4, 0, 2),
        (5, 1, 0),
        (6, 2, 1),
        (7, 1, 2),
        (8, 0, 1),
        (9, 1, 1),
    ]
    coords = [value for point in points for value in point]
    ops.block2D(2, 2, 1, 1, "quad", 1.0, "PlaneStrain", 1, *coords)
    assert ops.getNodeTags() == list(range(1, 10))
    assert ops.getEleTags() == [1]
    assert ops.eleNodes(1) == [1, 2, 5, 4]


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


def test_public_inventory_and_invalid_mesh_arguments(capsys):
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
    assert (
        "mesh line expects a tag, node count, node tags, ID, NDF and size"
        in capsys.readouterr().err
    )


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


@pytest.mark.parametrize(
    ("element", "class_tag", "bubble"),
    [("PFEMElementBubble", 143, False), ("PFEMElementCompressible", 142, True)],
)
@pytest.mark.parametrize("edit_pressure", [False, True])
def test_pfem_triangle_pressure_history(element, class_tag, bubble, edit_pressure):
    pinned = pytest.importorskip("openseespy.opensees")

    def history(module):
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 2)
        for tag, x, y in [(1, 0.0, 0.0), (2, 1.0, 0.0), (3, 0.0, 1.0)]:
            module.node(tag, x, y)
            module.node(10 + tag, x, y, "-ndf", 1)
            module.pressureConstraint(tag, 10 + tag)
        module.fix(1, 1, 1)
        module.fix(2, 0, 1)
        module.fix(3, 1, 0)
        module.fix(11, 1)
        tags = [1, 2, 3, 4] if bubble else [1, 2, 3]
        module.element(element, 1, *tags, 1.0, 0.02, 0.0, -1.0, 1.0, 100.0)
        assert module.getEleClassTags(1) == [class_tag]
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.test("NormDispIncr", 1.0e-11, 100)
        module.algorithm("Newton")
        module.integrator("PFEM")
        module.analysis("Transient")
        if edit_pressure:
            assert module.nodePressure(999, "ignored") == 0.0
            assert module.setNodePressure(999, 30.0) is None
            assert module.setNodePressure(3, 4.0, "ignored") is None
            assert module.nodePressure(3) == module.nodeVel(13, 1) == 4.0
        result = []
        for step in range(8):
            if edit_pressure and step == 2:
                assert module.setNodePressure(3, 9.0) is None
                assert module.nodePressure(3) == module.nodeVel(13, 1) == 9.0
            assert module.analyze(1, 0.02) == 0
            row = [
                module.nodeVel(2, 1),
                module.nodeVel(3, 2),
                module.nodePressure(2),
                module.nodePressure(3),
            ]
            if bubble:
                row.extend(module.nodeVel(4))
            result.append(row)
        module.wipe()
        assert module.nodePressure(3) == 0.0
        return result

    np.testing.assert_allclose(history(ops), history(pinned), atol=1.0e-8, rtol=1.0e-6)


@pytest.mark.parametrize("edit_pressure", [False, True])
def test_pfem_spatial_bubble_pressure_history(edit_pressure):
    pinned = pytest.importorskip("openseespy.opensees")

    def history(module):
        module.wipe()
        module.model("basic", "-ndm", 3, "-ndf", 3)
        coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        for tag, xyz in enumerate(coords, 1):
            module.node(tag, *xyz)
            module.node(10 + tag, *xyz, "-ndf", 1)
            module.pressureConstraint(tag, 10 + tag)
        module.fix(1, 1, 1, 1)
        module.fix(2, 0, 1, 1)
        module.fix(3, 1, 0, 1)
        module.fix(4, 1, 1, 0)
        module.fix(11, 1)
        module.element(
            "PFEMElementBubble", 1, 1, 2, 3, 4, 1.0, 0.02, 0.3, -0.5, -1.0, 100.0
        )
        assert module.getEleClassTags(1) == [189]
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.test("NormDispIncr", 1.0e-11, 100)
        module.algorithm("Newton")
        module.integrator("PFEM")
        module.analysis("Transient")
        if edit_pressure:
            assert module.nodePressure(999, "ignored") == 0.0
            assert module.setNodePressure(999, 30.0) is None
            assert module.setNodePressure(3, 4.0, "ignored") is None
            assert module.nodePressure(3) == module.nodeVel(13, 1) == 4.0
        result = []
        for step in range(8):
            if edit_pressure and step == 2:
                assert module.setNodePressure(3, 9.0) is None
                assert module.nodePressure(3) == module.nodeVel(13, 1) == 9.0
            assert module.analyze(1, 0.02) == 0
            row = [module.nodeVel(tag, tag - 1) for tag in range(2, 5)]
            row.extend(module.nodePressure(tag) for tag in range(1, 5))
            result.append(row)
        module.wipe()
        assert module.nodePressure(3) == 0.0
        return result

    np.testing.assert_allclose(history(ops), history(pinned), atol=1.0e-8, rtol=1.0e-6)


@pytest.mark.parametrize(
    "test_args",
    [
        ("NormDispIncr", 1e-10, 6),
        ("RelativeNormUnbalance", 1e-10, 6),
        ("NormDispAndUnbalance", 1e-10, 1e-10, 6, 0),
    ],
)
def test_analysis_queries_match_openseespy(test_args):
    pinned = pytest.importorskip("openseespy.opensees")

    def history(module):
        module.wipe()
        module.model("basic", "-ndm", 2, "-ndf", 2)
        module.node(7, 0.0, 0.0)
        module.node(13, 1.0, 0.0)
        module.fix(7, 1, 1)
        module.fix(13, 0, 1)
        module.mass(13, 2.0, 0.0)
        module.uniaxialMaterial("Elastic", 1, 100.0)
        module.element("truss", 1, 7, 13, 1, 1)
        module.timeSeries("Linear", 1)
        module.pattern("Plain", 1, 1)
        module.load(13, 4.0, 0.0)
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.algorithm("Newton")
        module.test(*test_args)
        module.integrator("Newmark", 0.5, 0.25)
        module.analysis("Transient")
        assert module.systemSize() == 0
        assert module.testIter() == 0
        assert all(norm == 0 for norm in module.testNorms())
        result = []
        for _ in range(3):
            assert module.analyze(1, 0.1) == 0
            assert module.systemSize() == 1
            assert module.nodeDOFs(7) == [-1, -1]
            assert module.nodeDOFs(13) == [0, -1]
            assert module.testNorm() == module.testNorms()
            result.append([module.testIter(), *module.testNorms()])
        module.wipe()
        return result

    np.testing.assert_allclose(history(ops), history(pinned), atol=1e-12, rtol=1e-10)


def test_creep_changes_between_python_analysis_steps():
    from openseespy import opensees as pinned
    from strut import opensees as actual

    def history(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0, 0)
            ops.node(2, 1, 0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.uniaxialMaterial(
                "TDConcrete", 1, -35, 3, 30000, 0.4, 7, -0.0005, 35, 28, 2, 0.6, 10, 0
            )
            ops.element("truss", 1, 1, 2, 1.0, 1)
            ops.uniaxialMaterial("Elastic", 2, 30000.0)
            ops.element("truss", 2, 1, 2, 1.0, 2)
            ops.timeSeries("Constant", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, -5.0, 0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.test("NormUnbalance", 1e-10, 20)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 1.0)
            ops.analysis("Static")
            ops.setTime(27.0)
            values = []
            for flag, increment, steps in [
                (0, 1.0, 1),
                (1, 7.0, 3),
                (0, 7.0, 1),
                (1, 7.0, 3),
            ]:
                assert ops.setCreep(flag) is None
                ops.integrator("LoadControl", increment)
                for _ in range(steps):
                    assert ops.analyze(1) == 0
                    values.append(ops.nodeDisp(2, 1))
            return values
        finally:
            ops.wipe()

    expected = history(pinned)
    assert abs(expected[0] - expected[-1]) > 1e-5
    assert history(actual) == pytest.approx(expected, abs=1e-11, rel=1e-8)


def test_strength_control_shared_rule_tag_and_hysteresis():
    from openseespy import opensees as pinned
    from strut import opensees as actual

    def history(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.hystereticBackbone("Bilinear", 11, 0.01, 10.0, 0.05, 16.0)
            ops.unloadingRule("Constant", 21, 0.98, 0.98)
            ops.stiffnessDegradation("Constant", 31, 1.04, 1.03)
            assert ops.strengthControl("Constant", 41, 0.97, 0.98) is None
            with pytest.raises(ops.OpenSeesError):
                ops.strengthDegradation("Constant", 41, 0.97, 0.98)
            ops.uniaxialMaterial("OOHysteretic", 1, 11, 21, 31, 41, 0.3, 0.6)
            ops.testUniaxialMaterial(1)
            values = []
            for strain in [0.0, 0.03, -0.035, 0.01, 0.045]:
                ops.setStrain(strain)
                values.append(ops.getStress())
            return values
        finally:
            ops.wipe()

    expected = history(pinned)
    assert expected[1] > 10.0 and expected[2] < -10.0
    assert history(actual) == pytest.approx(expected)


def test_lagrange_diaphragm_keeps_multipliers_after_reconfiguration():
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 1, 0, 0)
    ops.node(2, 1, 0, 3)
    ops.node(3, 0, 0, 3)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.fix(3, 0, 0, 1, 1, 1, 0)
    ops.geomTransf("Linear", 1, 0, 1, 0)
    ops.element("elasticBeamColumn", 1, 1, 2, 1.0, 3000, 1000, 0.1, 0.1, 0.1, 1)
    ops.rigidDiaphragm(3, 3, 2)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1, 1, -20, 0, 0, 0)
    ops.constraints("Lagrange")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-12, 30)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.25)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    assert ops.systemSize() == 30
    ops.test("NormDispIncr", 1e-11, 30)
    assert ops.analyze(1) == 0
    assert ops.systemSize() == 30
    ops.algorithm("ModifiedNewton")
    assert ops.analyze(1) == 0
    assert ops.systemSize() == 30
    ops.integrator("LoadControl", 0.125)
    assert ops.analyze(1) == 0
    assert ops.systemSize() == 30
    assert ops.nodeDisp(2, 1) == pytest.approx(0.02625)


def test_diaphragm_gravity_to_transient_keeps_committed_state():
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    for tag, x, y in [(1, 0, 0), (2, 1, 0), (3, 0, 1), (4, 1, 1)]:
        ops.node(tag, x, y, 0)
    for tag in [1, 2]:
        ops.fix(tag, 1, 1, 1, 1, 1, 1)
    for tag in [3, 4]:
        ops.mass(tag, 1, 1, 1, 0.2, 0.2, 0.2)
    ops.rigidDiaphragm(2, 3, 4)
    ops.geomTransf("Linear", 1, 0, 0, 1)
    for i in [1, 2]:
        ops.element("elasticBeamColumn", i, i, i + 2, 2, 1000, 450, 4, 2, 3, 1)
    ops.uniaxialMaterial("Steel01", 9, 100, 1000, 0.01)
    ops.element("truss", 9, 3, 4, 0.1, 9)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.eleLoad("-ele", 1, 2, "-type", "-beamUniform", 0, 0, -10)
    ops.constraints("Penalty", 1e10, 1e10)
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    assert ops.systemSize() == 24
    assert ops.nodeDisp(2, 2) == pytest.approx(-1.0e-9, abs=1e-12)
    assert ops.nodeDisp(4, 2) == pytest.approx(-0.002500001, abs=1e-11)
    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()
    ops.constraints("Transformation")
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    assert ops.eigen("-fullGenLapack", 3) == pytest.approx([2000.0, 2000.0, 4000.0])
    ops.timeSeries("Path", 2, "-dt", 0.01, "-values", 0, 0.5, 0.2, 0)
    ops.pattern("UniformExcitation", 2, 1, "-accel", 2)
    assert ops.analyze(2, 0.01) == 0
    assert ops.systemSize() == 9
    assert ops.nodeDisp(2, 2) == pytest.approx(0.0, abs=1e-12)
    assert ops.nodeDisp(4, 2) == pytest.approx(-0.00250000077, abs=2e-9)
    assert ops.nodeDisp(4, 1) == pytest.approx(-2.9339716557980335e-5, abs=1e-10)
    assert ops.getTime() == pytest.approx(0.02)


def test_plain_equal_dof_survives_wipe_analysis():
    ops.node(1, 0.0, 0.0)
    ops.node(2, 1.0, 0.0)
    ops.node(3, 1.0, 0.0)
    ops.fix(1, 1, 1)
    ops.fix(2, 0, 1)
    ops.fix(3, 0, 1)
    ops.uniaxialMaterial("Elastic", 1, 100.0)
    ops.element("truss", 1, 1, 2, 1.0, 1)
    ops.element("truss", 2, 1, 3, 2.0, 1)
    ops.equalDOF(2, 3, 1)

    def setup_static_analysis():
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-12, 5)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 1.0)
        ops.analysis("Static")

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 15.0, 0.0)
    setup_static_analysis()
    assert ops.analyze(1) == 0
    assert ops.nodeDisp(2, 1) == pytest.approx(0.05)
    assert ops.nodeDisp(3, 1) == pytest.approx(0.05)

    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()
    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    ops.load(3, 15.0, 0.0)
    setup_static_analysis()
    assert ops.analyze(1) == 0
    assert ops.nodeDisp(2, 1) == pytest.approx(0.1)
    assert ops.nodeDisp(3, 1) == pytest.approx(0.1)
    ops.reactions()
    assert ops.nodeReaction(1, 1) == pytest.approx(-30.0)


def test_live_nodal_mass_replaces_mass_after_gravity_and_during_transient():
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.node(2, 1.0)
    ops.node(3, 1.0)
    ops.fix(1, 1)
    ops.uniaxialMaterial("Elastic", 1, 100)
    ops.uniaxialMaterial("Elastic", 2, 120)
    ops.element("truss", 1, 1, 2, 1, 1, "-rho", 2.0)
    ops.element("truss", 2, 1, 3, 1, 2, "-rho", 4.0)
    ops.equalDOF(2, 3, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 10.0)
    ops.constraints("Transformation")
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    assert ops.nodeDisp(2, 1) == pytest.approx(1 / 22)
    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()
    ops.constraints("Transformation")
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    for mass, eigenvalue in ((3.0, 220 / 6), (0.0, 220 / 3), (-0.5, 88.0), (2.0, 44.0)):
        ops.mass(3, mass)
        assert ops.nodeMass(3, 1) == mass
        assert ops.eigen("-fullGenLapack", 1) == pytest.approx([eigenvalue])
    ops.timeSeries("Path", 2, "-dt", 0.1, "-values", 0.0, 0.5, 0.2, 0.0)
    ops.pattern("UniformExcitation", 2, 1, "-accel", 2)
    assert ops.analyze(2, 0.1) == 0
    assert ops.nodeDisp(2, 1) == pytest.approx(0.04094598283787473, abs=1e-12)
    assert ops.nodeDisp(3, 1) == pytest.approx(ops.nodeDisp(2, 1), abs=1e-12)
    ops.mass(3, 3.0)
    assert ops.analyze(1, 0.1) == 0
    assert ops.nodeDisp(2, 1) == pytest.approx(0.03718714869942433, abs=1e-12)
    assert ops.nodeVel(2, 1) == pytest.approx(-0.03005047548063848, abs=1e-12)


@pytest.mark.parametrize("paired", [False, True])
def test_path_file_extraction_and_equivalent_handler_eigen(tmp_path, paired):
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0)
    ops.node(2, 0)
    ops.fix(1, 1)
    ops.mass(2, 2)
    ops.uniaxialMaterial("Elastic", 1, 10)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
    values = tmp_path / "values.dat"
    values.write_bytes(b"+1.0e0\t2\r\n3 4*** End Data ***\n99")
    options = ("-dt", 0.5)
    expected = [1.5, 2, 2.5, 3, 3.5, 0, 0]
    if paired:
        times = tmp_path / "times.dat"
        times.write_bytes(b"0\t.5\n1\r\n1.5\n*** End Time ***\n99")
        options = ("-fileTime", str(times))
        expected[-2] = 4
    ops.timeSeries("Path", 1, "-filePath", str(values), *options)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1)
    ops.constraints("Transformation")
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.25)
    ops.analysis("Static")
    for index, factor in enumerate(expected, 1):
        assert ops.analyze(1) == 0
        assert ops.getTime() == pytest.approx(0.25 * index)
        assert ops.getLoadFactor(1) == pytest.approx(factor)
        assert ops.nodeDisp(2, 1) == pytest.approx(factor / 10, abs=1e-12)
    ops.wipeAnalysis()
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    assert ops.eigen("-fullGenLapack", 1) == pytest.approx([5.0])


def test_newmark_small_corrections_at_yield():
    # Reconstructing acceleration from total displacement stalls the residual
    # test at step 165. OpenSees updates velocity and acceleration directly.
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0)
    ops.node(2, 0, "-mass", 0.1)
    ops.fix(1, 1)
    ops.uniaxialMaterial("Steel01", 1, 0.55, 60, 0.01)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1, "-doRayleigh", 1)
    ops.rayleigh(0.2, 0.0, 0.0, 0.001)
    ops.timeSeries("Path", 1, "-dt", 0.1, "-values", 0.0, 10.0, -10.0, 0.0)
    ops.pattern("UniformExcitation", 1, 1, "-accel", 1)
    ops.algorithm("Newton")
    ops.system("BandGen")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    ops.test("NormUnbalance", 1e-12, 100)
    assert ops.analyze(300, 0.001) == 0
    assert ops.nodeDisp(2, 1) == pytest.approx(0.01690406640481987, abs=1e-12)
    assert ops.nodeVel(2, 1) == pytest.approx(0.38614702091857955, abs=1e-11)
    assert ops.nodeAccel(2, 1) == pytest.approx(-5.625970684738149, abs=1e-10)


def test_newmark_energy_includes_trial_rayleigh_force_after_yield():
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0)
    ops.node(2, 0, "-mass", 1)
    ops.fix(1, 1)
    ops.uniaxialMaterial("Steel01", 1, 1.0, 50.0, 0.0)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1, "-doRayleigh", 1)
    ops.rayleigh(0.0, 0.02, 0.0, 0.0)
    ops.timeSeries("Path", 1, "-dt", 0.03, "-values", 0.0, 50.0, -50.0, -50.0, 0.0)
    ops.pattern("UniformExcitation", 1, 1, "-accel", 1)
    ops.algorithm("Newton")
    ops.system("BandGen")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    ops.test("EnergyIncr", 5e-5, 10)
    assert ops.analyze(7, 0.01) == 0

    # On reversal, the spring regains its elastic tangent and current-stiffness
    # damping. OpenSees takes a second correction with that updated residual.
    assert ops.analyze(1, 0.01) == 0
    assert ops.testIter() == 2
    assert ops.nodeVel(2, 1) == pytest.approx(0.3190859913523317, abs=1e-12)
    assert ops.nodeAccel(2, 1) == pytest.approx(50.64843155241202, abs=1e-10)


def test_krylov_preserves_small_viscous_damper_correction():
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.node(2, 0.0, "-mass", 1.0)
    ops.fix(1, 1)
    ops.uniaxialMaterial("ViscousDamper", 1, 100.0, 20.0, 1.0)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
    ops.timeSeries("Constant", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1.0e-8)
    ops.test("FixedNumIter", 2)
    ops.algorithm("KrylovNewton")
    ops.system("BandGeneral")
    ops.numberer("Plain")
    ops.constraints("Plain")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    assert ops.analyze(1, 0.1) == 0
    # OpenSeesPy 3.8.0 applies the second correction even at this load scale.
    assert ops.nodeAccel(2, 1) == pytest.approx(8.2435275428277e-9, rel=1e-10, abs=0.0)


def test_displacement_control_after_adding_load_to_frozen_pattern():
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.node(2, 1.0)
    ops.fix(1, 1)
    ops.uniaxialMaterial("Elastic", 1, 10.0)
    ops.element("truss", 1, 1, 2, 1.0, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)

    def configure_static():
        ops.system("BandGeneral")
        ops.numberer("Plain")
        ops.constraints("Plain")
        ops.test("NormDispIncr", 1e-12, 5)
        ops.algorithm("Newton")

    configure_static()
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()
    ops.load(2, 1.0)
    ops.loadConst("-time", 0.0)
    assert ops.nodeUnbalance(2, 1) == 0.0
    ops.reactions()
    assert ops.nodeUnbalance(2, 1) == 1.0
    assert ops.nodeReaction(2, 1) == -1.0

    configure_static()
    ops.integrator("DisplacementControl", 2, 1, 0.1)
    ops.analysis("Static")
    for step, time in enumerate([1.0, 3.0, 6.0, 10.0], start=1):
        assert ops.analyze(1) == 0
        assert ops.getTime() == pytest.approx(time, abs=1e-12)
        assert ops.nodeDisp(2, 1) == pytest.approx(0.1 * step, abs=1e-12)
        assert ops.getLoadFactor(1) == 1.0
        assert ops.nodeUnbalance(2, 1) == 1.0


def test_displacement_control_preserves_one_step_with_rounded_displacement():
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 1.0, 0.0)
    ops.fix(1, 1, 1, 1)
    ops.fix(2, 0, 1, 1)
    ops.section("Elastic", 1, 3.0, 1.0, 1.0)
    ops.geomTransf("Linear", 1)
    ops.beamIntegration("Lobatto", 1, 1, 5)
    ops.element("forceBeamColumn", 1, 1, 2, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)

    def configure_static():
        ops.constraints("Transformation")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-8, 5)
        ops.algorithm("Newton")

    configure_static()
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()
    ops.load(2, 1.0, 0.0, 0.0)
    ops.loadConst("-time", 0.0)
    ops.reactions()

    configure_static()
    ops.integrator("DisplacementControl", 2, 1, 100.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    assert ops.nodeDisp(2, 1) == pytest.approx(100.0)
    # OpenSees commits once even if the displacement rounds one ULP away.
    assert ops.getTime() == pytest.approx(599.0)
