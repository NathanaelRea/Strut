"""Circular spring mesh with nonuniform weights under cyclic axial load and bending."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 3, "-ndf", 6)
ops.node(1, 0, 0, 0)
ops.node(2, 2, 0, 0)
ops.fix(1, 1, 1, 1, 1, 1, 1)
ops.fix(2, 0, 1, 1, 1, 0, 0)
ops.uniaxialMaterial("Steel01", 1, 4, 200, 0.25)
ops.element(
    "multipleNormalSpring",
    1,
    1,
    2,
    3,
    "-mat",
    1,
    "-shape",
    "round",
    "-size",
    2,
    "-lambda",
    1.5,
)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 12, 0, 0, 0, 1, 2)
for response in ("force", "localForce", "basicForce", "basicDeformation"):
    ops.recorder(
        "Element",
        "-precision",
        16,
        "-file",
        f"{response}.out",
        "-time",
        "-ele",
        1,
        response,
    )
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "disp.out",
    "-time",
    "-node",
    2,
    "-dof",
    1,
    5,
    6,
    "disp",
)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-11, 50)
ops.algorithm("Newton")
ops.integrator("LoadControl", 0.1)
ops.analysis("Static")
for increment, steps in ((0.1, 10), (-0.1, 16), (0.1, 10)):
    ops.integrator("LoadControl", increment)
    if ops.analyze(steps) != 0:
        raise RuntimeError("Normal spring analysis failed")
