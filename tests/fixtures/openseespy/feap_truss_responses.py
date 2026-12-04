if "ops" not in globals():
    import openseespy.opensees as ops


ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.node(1, 0.0, 0.0)
ops.node(2, 4.0, 3.0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.element("fTruss", 1, 1, 2, 2.0, 1500.0)
ops.mass(2, 1.0, 0.0)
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
    "axialForce",
    "deformation",
    "rayleighForces",
)
for name in responses:
    ops.recorder("Element", "-file", f"{name}.out", "-time", "-ele", 1, name)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 120.0, 0.0)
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
