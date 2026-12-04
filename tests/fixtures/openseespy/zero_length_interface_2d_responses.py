if "ops" not in globals():
    import openseespy.opensees as ops


ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.node(1, 0.0, 0.0)
ops.node(2, 0.0, 0.0)
ops.fix(1, 1, 1)
ops.mass(2, 1.0, 1.0)
ops.model("basic", "-ndm", 2, "-ndf", 3)
ops.node(11, -0.5, 0.0)
ops.node(12, 0.5, 0.0)
for tag in (11, 12):
    ops.fix(tag, 1, 1, 1)
ops.uniaxialMaterial("Elastic", 10, 180.0)
ops.element("zeroLength", 10, 1, 2, "-mat", 10, 10, "-dir", 1, 2)
ops.element(
    "zeroLengthInterface2D",
    1,
    "-sNdNum",
    1,
    "-pNdNum",
    2,
    "-dof",
    2,
    3,
    "-Nodes",
    2,
    11,
    12,
    10000.0,
    4000.0,
    20.0,
)
ops.rayleigh(0.0, 0.001, 0.002, 0.003)
responses = (
    "force",
    "forces",
    "globalForce",
    "globalForces",
    "dampingForce",
    "dampingForces",
    "dynamicForce",
    "dynamicForces",
    "inertialForce",
    "inertialForces",
    "stiff",
    "stiffness",
    "pressure",
    "gap",
    "axialForce",
    "localForce",
    "localForces",
    "deformation",
    "rayleighForces",
)
for name in responses:
    ops.recorder("Element", "-file", f"{name}.out", "-time", "-ele", 1, name)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 13.0, 120.0)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-10, 20)
ops.algorithm("Newton")
ops.integrator("Newmark", 0.5, 0.25)
ops.analysis("Transient")
ops.analyze(10, 0.02)
for name in responses:
    ops.eleResponse(1, name)
ops.wipe()
