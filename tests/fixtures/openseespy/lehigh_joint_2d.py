"""Rotated Lehigh joint with nine uniaxial springs under reversing load."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 3)
for tag, x, y in ((1, -1.6, -1.2), (2, -0.9, 1.2), (3, 1.6, 1.2), (4, 0.9, -1.2)):
    ops.node(tag, x, y)
for tag in (1, 2, 4):
    ops.fix(tag, 1, 1, 1)
ops.uniaxialMaterial("Steel01", 11, 1.2, 75, 0.12)
ops.uniaxialMaterial("Steel02", 12, 2.4, 90, 0.15, 20, 0.925, 0.15)
ops.uniaxialMaterial("Elastic", 13, 34)
ops.element("LehighJoint2D", 1, 1, 2, 3, 4, 11, 12, 13, 11, 12, 13, 11, 12, 13)

for response in ("globalForces", "localForces", "elementForces", "defo"):
    ops.recorder(
        "Element", "-precision", 16, "-file", f"{response}.out", "-ele", 1, response
    )
ops.recorder(
    "Node", "-precision", 16, "-file", "disp.out", "-node", 3, "-dof", 1, 2, 3, "disp"
)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "reaction.out",
    "-node",
    1,
    "-dof",
    1,
    2,
    3,
    "reaction",
)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(3, 1, -0.22, 0.28)
ops.constraints("Plain")
ops.numberer("RCM")
ops.system("BandGeneral")
ops.test("NormUnbalance", 1e-10, 70)
ops.algorithm("Newton")
ops.integrator("DisplacementControl", 3, 1, 0.004)
ops.analysis("Static")
for increment, steps in ((0.004, 20), (-0.004, 38), (0.004, 28)):
    ops.integrator("DisplacementControl", 3, 1, increment)
    if ops.analyze(steps) != 0:
        raise RuntimeError("Lehigh joint analysis failed")
    for name in ("globalForces", "localForces", "basicForces", "Deformation"):
        ops.eleResponse(1, name)
