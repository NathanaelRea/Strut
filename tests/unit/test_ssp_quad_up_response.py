from pathlib import Path

import pytest

STRESS = ("stress", "stresses", "stress2D3")
STRAIN = ("strain", "strains", "strain2D3")


def _pm4sand_gravity(ops, work: Path):
    ops.wipe()
    work.mkdir()
    paths = {kind: work / f"{kind}.out" for kind in ("stress", "strain")}
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        for tag, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)), 1):
            ops.node(tag, x, y)
            ops.fix(tag, int(tag <= 2), int(tag <= 2), 1)
        ops.equalDOF(3, 4, 1, 2)

        # Material, element and integration parameters from PM4Sand_Cyc_Cal.py.
        ops.nDMaterial(
            "PM4Sand",
            1,
            0.5,
            476.0,
            0.53,
            1.42,
            101.325,
            -1.0,
            0.8,
            0.5,
            0.5,
            0.1,
            -1.0,
            -1.0,
            250.0,
            -1.0,
            26.0,
            1.0 / 3.0,
            2.0,
            -1.0,
            -1.0,
            10.0,
            1.5,
            0.01,
            -1.0,
            -1.0,
        )
        ops.element(
            "SSPquadUP", 1, 1, 2, 3, 4, 1, 1.0, 2.2e6, 1.0, 1e-9, 1e-9, 0.65, 1e-5
        )
        for kind, path in paths.items():
            ops.recorder(
                "Element",
                "-file",
                str(path),
                "-precision",
                16,
                "-time",
                "-ele",
                1,
                kind,
            )
        ops.constraints("Transformation")
        ops.test("NormDispIncr", 1e-5, 35)
        ops.algorithm("Newton")
        ops.numberer("RCM")
        ops.system("FullGeneral")
        ops.integrator("Newmark", 5.0 / 6.0, 4.0 / 9.0)
        damping = 0.04 / 20.2
        ops.rayleigh(damping, damping * 4.0, 0.0, 0.0)
        ops.analysis("Transient")
        ops.timeSeries("Path", 1, "-values", 0, 1, 1, "-time", 0.0, 100.0, 1e10)
        ops.pattern("Plain", 1, 1)
        ops.load(3, 0.0, -101.325, 0.0)
        ops.load(4, 0.0, -101.325, 0.0)
        ops.updateMaterialStage("-material", 1, "-stage", 0)
        assert ops.analyze(100, 1.0) == 0
        assert ops.getTime() == 100.0
        response = {kind: ops.eleResponse(1, kind) for kind in (*STRESS, *STRAIN)}
        assert ops.setParameter("-val", 0, "-ele", 1, "FirstCall", "1") is None
        assert ops.setParameter("-val", 0.3, "-ele", 1, "poissonRatio", "1") is None
    finally:
        ops.wipe()
    recorder = {
        kind: [float(value) for value in path.read_text().splitlines()[-1].split()]
        for kind, path in paths.items()
    }
    return response, recorder


def test_ssp_quad_up_queries_match_pm4sand_gravity_recorders(tmp_path):
    from openseespy import opensees as pinned
    from strut import opensees as native

    expected, reference_recorders = _pm4sand_gravity(pinned, tmp_path / "pinned")
    result, native_recorders = _pm4sand_gravity(native, tmp_path / "native")
    assert expected["stress"] == pytest.approx(
        [-101.3169742500416, -202.63394850008322, 0]
    )
    for kind in (*STRESS, *STRAIN):
        field = "stress" if kind in STRESS else "strain"
        assert reference_recorders[field][0] == native_recorders[field][0] == 100.0
        assert expected[kind] == pytest.approx(reference_recorders[field][1:])
        assert result[kind] == pytest.approx(
            native_recorders[field][1:], rel=1e-10, abs=1e-12
        )
        assert result[kind] == pytest.approx(expected[kind], rel=1e-8, abs=1e-10)


def _start_transformation_newmark(ops):
    ops.constraints("Transformation")
    ops.test("NormDispIncr", 1e-10, 10)
    ops.algorithm("Newton")
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")


def _changing_transient_constraints(ops):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 1, "-ndf", 1)
        for node in (1, 2, 3):
            ops.node(node, 0.0)
        ops.fix(1, 1)
        ops.fix(3, 1)
        ops.uniaxialMaterial("Elastic", 1, 10.0)
        for node in (2, 3):
            ops.mass(node, 1.0)
            ops.element("zeroLength", node - 1, 1, node, "-mat", 1, "-dir", 1)

        ops.timeSeries("Constant", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 2.0)
        ops.load(3, 2.0)
        _start_transformation_newmark(ops)

        def step():
            assert ops.analyze(1, 1.0) == 0
            return [
                response(node, 1)
                for node in (2, 3)
                for response in (ops.nodeDisp, ops.nodeVel, ops.nodeAccel)
            ]

        states = [step()]
        ops.timeSeries("Path", 2, "-time", 1.0, 2.0, 4.0, "-values", 0.0, 0.2, 0.4)
        ops.pattern("Plain", 2, 2)
        ops.sp(2, 1, 1.0)
        ops.remove("sp", 3, 1)
        # Without a pattern tag, remove searches only domain fixities.
        ops.remove("sp", 2, 1)
        states.append(step())

        ops.remove("timeSeries", 2)
        ops.timeSeries("Constant", 2)
        states.append(step())
        ops.remove("loadPattern", 2)
        ops.pattern("Plain", 2, 2)
        ops.sp(2, 1, 0.1)
        states.append(step())
        ops.remove("loadPattern", 2)
        states.append(step())
        return states
    finally:
        ops.wipe()


def test_transient_transformation_updates_pattern_sps_and_domain_fixities():
    from openseespy import opensees as pinned
    from strut import opensees as native

    expected = _changing_transient_constraints(pinned)
    assert [state[0] for state in expected[1:4]] == pytest.approx([0.2, 0.3, 0.1])
    assert expected[1][1:3] == pytest.approx(expected[0][1:3])
    assert expected[0][3] == 0.0 and expected[1][3] > 0.0
    for actual, reference in zip(
        _changing_transient_constraints(native), expected, strict=True
    ):
        assert actual == pytest.approx(reference, rel=1e-9, abs=1e-11)


def test_transformation_pattern_sp_on_slave_restrains_next_independent_dof():
    from strut import opensees as ops

    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        for node in (1, 2, 3):
            ops.node(node, 0.0, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(3, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 10.0)
        for node in (2, 3):
            ops.mass(node, 1.0, 1.0)
            ops.element("zeroLength", node - 1, 1, node, "-mat", 1, 1, "-dir", 1, 2)
        ops.equalDOF(2, 3, 1)
        ops.timeSeries("Constant", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(3, 0.0, 2.0)
        _start_transformation_newmark(ops)
        assert ops.analyze(1, 1.0) == 0

        ops.timeSeries("Constant", 2)
        ops.pattern("Plain", 2, 2)
        ops.sp(2, 1, 0.2)
        ops.sp(3, 1, 0.2)
        ops.remove("sp", 3, 2)
        assert ops.analyze(1, 1.0) == 0
        assert ops.nodeDisp(3) == pytest.approx([0.2, 0.0])

        ops.remove("loadPattern", 2)
        assert ops.analyze(1, 1.0) == 0
        assert ops.nodeDisp(3) == pytest.approx([2.0 / 35.0, 1.0 / 7.0])
    finally:
        ops.wipe()


def test_transformation_adds_retained_sp_increment_after_the_slave_predictor():
    from strut import opensees as ops

    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        for node in (1, 2, 3, 4):
            ops.node(node, 0.0, 0.0)
        ops.fix(1, 1, 1)
        ops.fix(4, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 10.0)
        for node in (2, 3):
            ops.element("zeroLength", node - 1, 1, node, "-mat", 1, 1, "-dir", 1, 2)
        ops.element("zeroLength", 3, 1, 4, "-mat", 1, "-dir", 1)
        ops.equalDOF(2, 3, 1, 2)
        _start_transformation_newmark(ops)
        assert ops.analyze(1, 1.0) == 0

        ops.timeSeries("Constant", 2)
        ops.pattern("Plain", 2, 2)
        ops.sp(2, 2, 0.1)
        ops.sp(3, 2, 0.1)
        ops.timeSeries("Path", 3, "-time", 1.0, 4.0, "-values", 0.0, 0.3)
        ops.pattern("Plain", 3, 3)
        ops.sp(2, 1, 1.0)
        for retained, slave in ((0.1, 0.2), (0.2, 0.3)):
            assert ops.analyze(1, 1.0) == 0
            assert ops.nodeDisp(2) == pytest.approx([retained, 0.1])
            assert ops.nodeDisp(3) == pytest.approx([slave, 0.1])
    finally:
        ops.wipe()
