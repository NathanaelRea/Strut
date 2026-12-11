import pytest
from _opensees_subprocess import run_pinned_solve


def beam_model(ops, *options):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0)
        ops.node(2, 2, 0)
        ops.fix(1, 1, 1, 1)
        ops.fix(2, 1, 0, 0)
        ops.geomTransf("Linear", 1)
        ops.element("elasticBeamColumn", 1, 1, 2, 1, 100, 1, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 0, 60, 30)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("Diagonal", *options)
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 1)
        ops.analysis("Static")
        assert ops.analyze(1) == 0
        return ops.nodeDisp(2) + ops.printB("-ret")
    finally:
        ops.wipe()


@pytest.mark.parametrize("option", ["lumped", "-lumped"])
def test_python_diagonal_lumps_constrained_beam_rows(option):
    from strut import opensees

    # The fourth and fifth entries are the full, unmodified force residual.
    default = run_pinned_solve(__file__, "beam_model")
    assert default == pytest.approx([0, 0.4, 0.15, 22.5, 60])
    expected = run_pinned_solve(__file__, "beam_model", option)
    assert expected == pytest.approx([0, -0.2, 0.1, 105, -20])
    assert beam_model(opensees) == pytest.approx(default)
    assert beam_model(opensees, option) == pytest.approx(expected)


def lumped_zero_model(ops):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 1, "-ndf", 1)
        ops.node(1, 0)
        ops.node(2, 0)
        ops.fix(1, 1)
        ops.uniaxialMaterial("Elastic", 1, 10)
        ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("Diagonal", "-lumped")
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 1)
        ops.analysis("Static")
        return [ops.analyze(1), ops.getTime(), *ops.nodeDisp(2)]
    finally:
        ops.wipe()


def test_python_diagonal_lumped_stiffness_can_have_zero_pivot():
    from strut import opensees

    assert run_pinned_solve(__file__, "lumped_zero_model") == [-3, 0, 0]
    assert lumped_zero_model(opensees) == [-3, 0, 0]


def dynamic_model(ops):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 1, "-ndf", 1)
        for tag in range(1, 4):
            ops.node(tag, tag - 1)
        ops.fix(1, 1)
        ops.uniaxialMaterial("Elastic", 1, 10)
        for tag in range(1, 3):
            ops.element(
                "truss",
                tag,
                tag,
                tag + 1,
                1,
                1,
                "-rho",
                3,
                "-cMass",
                1,
                "-doRayleigh",
                1,
            )
        ops.rayleigh(0.1, 0, 0, 0)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("Diagonal", "-lumped")
        ops.algorithm("Linear")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")
        assert ops.analyze(1, 0.2) == 0
        return [ops.nodeDisp(2, 1), ops.nodeDisp(3, 1)] + ops.printB("-ret")
    finally:
        ops.wipe()


def test_python_diagonal_lumped_newmark_with_consistent_mass_and_rayleigh_damping():
    from strut import opensees

    expected = run_pinned_solve(__file__, "dynamic_model")
    u = 0.2 / 303
    assert expected == pytest.approx([u, 0.0, 0.2 - 222 * u, -40.5 * u], abs=1e-12)
    assert dynamic_model(opensees) == pytest.approx(expected, abs=1e-12)


def rocking_model(ops, *options):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0)
        ops.node(2, 0, 1.3)
        ops.fix(1, 1, 1, 1)
        ops.fix(2, 1, 0, 1)
        ops.mass(2, 0, 1, 0)
        ops.element("RockingBC", 1, 2, 1, 9, 500000, 0, -4000, 0.7, 1, 0)
        ops.timeSeries("Constant", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 0, -100, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("Diagonal", *options)
        ops.test("NormDispIncr", 1e4, 10)
        ops.algorithm("Newton")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")
        assert ops.analyze(1, 0.01) == 0
        return [ops.nodeDisp(2, 2)]
    finally:
        ops.wipe()


@pytest.mark.parametrize("options", [(), ("-lumped",)])
def test_rocking_newmark_diagonal_preserves_constrained_rows(options):
    from strut import opensees

    expected = run_pinned_solve(__file__, "rocking_model", *options)
    assert rocking_model(opensees, *options) == pytest.approx(expected, abs=1e-12)


def rocking_trial_motion(ops, system, options, initial_motion):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0)
        ops.node(2, 0, 1.3)
        ops.fix(1, 1, 1, 1)
        ops.mass(2, 1, 2, 1)
        ops.element("RockingBC", 1, 2, 1, 9, 500000, 0, -4000, 0.7, 1, 0)
        ops.rayleigh(0, 0.1, 0, 0)
        if initial_motion == "free_velocity":
            ops.setNodeVel(2, 1, 0.001, "-commit")
        elif initial_motion == "fixed_acceleration":
            ops.setNodeAccel(1, 1, 0.001, "-commit")
        ops.timeSeries("Constant", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1, -100, 2)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system(system, *options)
        ops.test("NormDispIncr", 1e4, 10)
        ops.algorithm("Newton")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")
        assert ops.analyze(1, 0.001) == 0
        return ops.nodeDisp(2)
    finally:
        ops.wipe()


@pytest.mark.parametrize(
    "system,options", [("FullGeneral", []), ("Diagonal", []), ("Diagonal", ["-lumped"])]
)
@pytest.mark.parametrize(
    "initial_motion", ["rest", "free_velocity", "fixed_acceleration"]
)
def test_rocking_contact_damping_uses_trial_motion(system, options, initial_motion):
    from strut import opensees

    expected = run_pinned_solve(
        __file__, "rocking_trial_motion", system, options, initial_motion
    )
    assert rocking_trial_motion(
        opensees, system, options, initial_motion
    ) == pytest.approx(expected, abs=1e-12)
