if "ops" not in globals():
    import openseespy.opensees as ops


ops.wipe()
ops.model("basic", "-ndm", 3, "-ndf", 3)
ops.node(1, 0.0, 0.0, 0.0)
ops.node(2, 0.0, 0.0, 0.0)
ops.fix(1, 1, 1, 1)
ops.mass(2, 1.0, 1.0, 1.0)
ops.uniaxialMaterial("Elastic", 10, 180.0)
ops.element("zeroLength", 10, 1, 2, "-mat", 10, 10, 10, "-dir", 1, 2, 3)
ops.element(
    "zeroLengthImpact3D", 1, 2, 1, 3, 0.0005, 0.35, 4000.0, 10000.0, 1500.0, 0.0012, 2.0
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
    "deformation",
    "rayleighForces",
)
for name in responses:
    ops.recorder("Element", "-file", f"{name}.out", "-time", "-ele", 1, name)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 13.0, 6.0, -120.0)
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
