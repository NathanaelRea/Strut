"""Beam contact with a rotating primary element and cyclic secondary-node loads."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 3, "-ndf", 6)
ops.node(1, 0, 0, 0)
ops.node(2, 2, 0, 0)
ops.fix(1, 1, 1, 1, 1, 1, 1)
ops.fix(2, 1, 1, 1, 0, 0, 0)
ops.geomTransf("Linear", 1, 0, 0, 1)
ops.element("elasticBeamColumn", 1, 1, 2, 1, 600, 300, 1, 1, 1, 1)
ops.model("basic", "-ndm", 3, "-ndf", 3)
ops.node(3, 0.85, 0.1, 0)
ops.node(4, 0.85, 0.1, 0)
ops.fix(4, 1, 1, 1)
ops.uniaxialMaterial("Elastic", 10, 200)
ops.element("zeroLength", 2, 4, 3, "-mat", 10, 10, 10, "-dir", 1, 2, 3)
ops.nDMaterial("ContactMaterial3D", 2, 0.32, 120, 0.45, 0)
ops.node(5, 0, 0, 0)
ops.fix(5, 0, 1, 1)
ops.element("BeamContact3D", 3, 1, 2, 3, 5, 0.1, 1, 2, 1e-9, 1e-9)
ops.timeSeries("Constant", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 0, 0, 0, 0.25, 0.1, 0.1)
ops.timeSeries(
    "Path",
    2,
    "-dt",
    1,
    "-values",
    0,
    0.2,
    0.4,
    0.7,
    1,
    0.5,
    0,
    -0.5,
    -0.7,
    0,
    0.35,
    0.55,
    0.7,
    0.55,
    0.3,
    0,
)
ops.pattern("Plain", 2, 2)
ops.load(3, 7, -13, 5)
for response in (
    "force",
    "frictionforce",
    "forcescalar",
    "primaryforce",
    "primarymoment",
    "primaryreaction",
    "slip",
):
    ops.recorder(
        "Element",
        "-precision",
        16,
        "-file",
        f"{response}.out",
        "-time",
        "-ele",
        3,
        response,
    )
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "displacement.out",
    "-time",
    "-node",
    3,
    "-dof",
    1,
    2,
    3,
    "disp",
)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "beam_rotation.out",
    "-time",
    "-node",
    2,
    "-dof",
    4,
    5,
    6,
    "disp",
)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "multiplier.out",
    "-time",
    "-node",
    5,
    "-dof",
    1,
    "disp",
)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-12, 80)
ops.algorithm("Newton")
ops.integrator("LoadControl", 1)
ops.analysis("Static")
for _ in range(15):
    if ops.analyze(1) != 0:
        raise RuntimeError("Beam contact failed to converge")
